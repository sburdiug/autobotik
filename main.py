import argparse
import asyncio

from bot.app import PostgresConnectionRefusedError, run


async def observe(port: int):
    from bot.local_ui import start_local_ui

    runner = await start_local_ui(None, port)
    print(f"Autobotico · только наблюдение · http://127.0.0.1:{port}/", flush=True)
    try:
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Autobotico")
    parser.add_argument("--ui", nargs="?", const=8765, type=int, metavar="PORT",
                        help="Start the local browser dashboard on 127.0.0.1 (default port 8765).")
    parser.add_argument("--ui-only", action="store_true", help="Run the dashboard without Telegram polling.")
    parser.add_argument("--observe", action="store_true", help="Local observation only, no accounts or chat sends.")
    parser.add_argument("--chat-presets", action="store_true",
                        help="Automatically match a preset to the channel name when no selection is saved.")
    args = parser.parse_args()
    if args.ui is not None and not 1 <= args.ui <= 65535:
        parser.error("--ui PORT must be between 1 and 65535")
    ui_port = (args.ui or 8765) if args.ui_only else args.ui
    try:
        if args.observe:
            asyncio.run(observe(args.ui or 3005))
        else:
            asyncio.run(run(ui_port=ui_port, telegram_enabled=not args.ui_only, chat_presets=args.chat_presets))
    except KeyboardInterrupt:
        pass
    except PostgresConnectionRefusedError as exc:
        parser.exit(1, f"{exc}\n")
