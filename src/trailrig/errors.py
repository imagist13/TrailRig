"""TrailRig exception hierarchy."""


class TrailRigError(Exception):
    """Base exception for TrailRig."""


class ConfigurationError(TrailRigError):
    """Raised when a configuration cannot be loaded or validated."""


class ActionParseError(TrailRigError):
    """Raised when model output cannot be parsed into a valid action."""


class HarnessError(TrailRigError):
    """Raised when a harness cannot execute an action."""


class RewardError(TrailRigError):
    """Raised when a reward cannot be computed."""
