"""Custom exceptions shared across the application."""


class ImageError(ValueError):
    """The uploaded file is missing, too large/small, or not a valid image."""


class InputError(ValueError):
    """Form / JSON input is missing or invalid."""


class ModelUnavailable(RuntimeError):
    """A trained model (or a library needed to run it) is not available."""
