from .models import MLProfileRecord, MLRuntimeSettingsRecord

_ML_PROFILE_COLUMNS = """
    id,
    telegram_user_id,
    profile_name,
    description,
    is_enabled,
    use_supervised,
    use_unsupervised,
    supervised_artifact_key,
    unsupervised_artifact_key,
    reply_threshold,
    use_risk_tags,
    use_cluster_summary,
    extra_config_json,
    created_at,
    updated_at
"""


class DatabaseMLMixin:

    # ------------------------------------------------------------------
    # Runtime settings (active profile pointer)
    # ------------------------------------------------------------------

    async def ensure_user_ml_runtime_settings(
        self,
        telegram_user_id: int,
    ) -> MLRuntimeSettingsRecord:
        """Get-or-create the ML runtime settings row for the user."""
        query = """
        INSERT INTO tg_user_ml_runtime_settings(telegram_user_id)
        VALUES ($1)
        ON CONFLICT (telegram_user_id) DO NOTHING;

        SELECT telegram_user_id, active_profile_id, updated_at
        FROM tg_user_ml_runtime_settings
        WHERE telegram_user_id = $1;
        """
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO tg_user_ml_runtime_settings(telegram_user_id)
                VALUES ($1)
                ON CONFLICT (telegram_user_id) DO NOTHING;
                """,
                telegram_user_id,
            )
            row = await conn.fetchrow(
                """
                SELECT telegram_user_id, active_profile_id, updated_at
                FROM tg_user_ml_runtime_settings
                WHERE telegram_user_id = $1;
                """,
                telegram_user_id,
            )
        return self._row_to_ml_runtime_settings(row)

    async def get_user_ml_runtime_settings(
        self,
        telegram_user_id: int,
    ) -> MLRuntimeSettingsRecord | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT telegram_user_id, active_profile_id, updated_at
                FROM tg_user_ml_runtime_settings
                WHERE telegram_user_id = $1;
                """,
                telegram_user_id,
            )
        return self._row_to_ml_runtime_settings(row) if row is not None else None

    async def set_user_active_ml_profile(
        self,
        telegram_user_id: int,
        profile_id: int | None,
    ) -> MLRuntimeSettingsRecord | None:
        query = """
        INSERT INTO tg_user_ml_runtime_settings(telegram_user_id, active_profile_id, updated_at)
        VALUES ($1, $2, NOW())
        ON CONFLICT (telegram_user_id) DO UPDATE
            SET active_profile_id = EXCLUDED.active_profile_id,
                updated_at = NOW()
        RETURNING telegram_user_id, active_profile_id, updated_at;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, telegram_user_id, profile_id)
        return self._row_to_ml_runtime_settings(row) if row is not None else None

    # ------------------------------------------------------------------
    # Profiles — read
    # ------------------------------------------------------------------

    async def list_user_ml_profiles(
        self,
        telegram_user_id: int,
        *,
        enabled_only: bool = False,
    ) -> list[MLProfileRecord]:
        if enabled_only:
            query = f"""
            SELECT {_ML_PROFILE_COLUMNS}
            FROM tg_user_ml_profiles
            WHERE telegram_user_id = $1 AND is_enabled = TRUE
            ORDER BY created_at ASC, id ASC;
            """
        else:
            query = f"""
            SELECT {_ML_PROFILE_COLUMNS}
            FROM tg_user_ml_profiles
            WHERE telegram_user_id = $1
            ORDER BY created_at ASC, id ASC;
            """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, telegram_user_id)
        return [self._row_to_ml_profile(row) for row in rows]

    async def get_user_ml_profile(
        self,
        telegram_user_id: int,
        profile_id: int,
    ) -> MLProfileRecord | None:
        query = f"""
        SELECT {_ML_PROFILE_COLUMNS}
        FROM tg_user_ml_profiles
        WHERE telegram_user_id = $1 AND id = $2;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, telegram_user_id, profile_id)
        return self._row_to_ml_profile(row) if row is not None else None

    async def get_user_active_ml_profile(
        self,
        telegram_user_id: int,
    ) -> MLProfileRecord | None:
        """Return the currently active ML profile, or None if not set."""
        query = f"""
        SELECT p.{_ML_PROFILE_COLUMNS.replace(chr(10), chr(10) + "p.")}
        FROM tg_user_ml_runtime_settings s
        JOIN tg_user_ml_profiles p
            ON p.id = s.active_profile_id
           AND p.telegram_user_id = s.telegram_user_id
        WHERE s.telegram_user_id = $1;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, telegram_user_id)
        return self._row_to_ml_profile(row) if row is not None else None

    # ------------------------------------------------------------------
    # Profiles — write
    # ------------------------------------------------------------------

    async def create_user_ml_profile(
        self,
        telegram_user_id: int,
        profile_name: str,
        *,
        description: str = "",
        use_supervised: bool = True,
        use_unsupervised: bool = True,
        supervised_artifact_key: str = "",
        unsupervised_artifact_key: str = "",
        reply_threshold: float | None = None,
        use_risk_tags: bool = True,
        use_cluster_summary: bool = True,
        extra_config_json: str = "{}",
    ) -> MLProfileRecord | None:
        query = f"""
        INSERT INTO tg_user_ml_profiles (
            telegram_user_id,
            profile_name,
            description,
            use_supervised,
            use_unsupervised,
            supervised_artifact_key,
            unsupervised_artifact_key,
            reply_threshold,
            use_risk_tags,
            use_cluster_summary,
            extra_config_json
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
        ON CONFLICT (telegram_user_id, profile_name) DO NOTHING
        RETURNING {_ML_PROFILE_COLUMNS};
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                telegram_user_id,
                profile_name.strip(),
                description.strip(),
                use_supervised,
                use_unsupervised,
                supervised_artifact_key.strip(),
                unsupervised_artifact_key.strip(),
                reply_threshold,
                use_risk_tags,
                use_cluster_summary,
                extra_config_json or "{}",
            )
        return self._row_to_ml_profile(row) if row is not None else None

    async def set_ml_profile_enabled(
        self,
        telegram_user_id: int,
        profile_id: int,
        is_enabled: bool,
    ) -> MLProfileRecord | None:
        query = f"""
        UPDATE tg_user_ml_profiles
        SET is_enabled = $3, updated_at = NOW()
        WHERE telegram_user_id = $1 AND id = $2
        RETURNING {_ML_PROFILE_COLUMNS};
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, telegram_user_id, profile_id, is_enabled)
        return self._row_to_ml_profile(row) if row is not None else None

    # ------------------------------------------------------------------
    # Row converters
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_ml_profile(row) -> MLProfileRecord:
        return MLProfileRecord(
            id=int(row["id"]),
            telegram_user_id=int(row["telegram_user_id"]),
            profile_name=(row["profile_name"] or "").strip(),
            description=(row["description"] or "").strip(),
            is_enabled=bool(row["is_enabled"]),
            use_supervised=bool(row["use_supervised"]),
            use_unsupervised=bool(row["use_unsupervised"]),
            supervised_artifact_key=(row["supervised_artifact_key"] or "").strip(),
            unsupervised_artifact_key=(row["unsupervised_artifact_key"] or "").strip(),
            reply_threshold=float(row["reply_threshold"]) if row["reply_threshold"] is not None else None,
            use_risk_tags=bool(row["use_risk_tags"]),
            use_cluster_summary=bool(row["use_cluster_summary"]),
            extra_config_json=(row["extra_config_json"] or "{}").strip(),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_ml_runtime_settings(row) -> MLRuntimeSettingsRecord:
        return MLRuntimeSettingsRecord(
            telegram_user_id=int(row["telegram_user_id"]),
            active_profile_id=int(row["active_profile_id"]) if row["active_profile_id"] is not None else None,
            updated_at=row["updated_at"],
        )
