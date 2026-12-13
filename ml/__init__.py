"""ML package — runtime inference layer.

Public API used by the rest of the application.
Training scripts live in ml/training/ and are not imported here.
"""

from .analysis_result import (
    MLAnalysisResult,
    MLReplyHints,
    MLRiskHints,
    MLTopicHints,
    build_ml_analysis_result,
)
from .artifact_loader import MLArtifactLoader, SupervisedArtifact, UnsupervisedArtifact
from .profile import MLProfileConfig, make_default_profile, ml_profile_from_db_record
from .runtime import ChatMLRuntime
from .service import MLService

__all__ = [
    # analysis result
    "MLAnalysisResult",
    "MLReplyHints",
    "MLRiskHints",
    "MLTopicHints",
    "build_ml_analysis_result",
    # artifact loader
    "MLArtifactLoader",
    "SupervisedArtifact",
    "UnsupervisedArtifact",
    # profile
    "MLProfileConfig",
    "make_default_profile",
    "ml_profile_from_db_record",
    # runtime
    "ChatMLRuntime",
    # service (facade)
    "MLService",
]
