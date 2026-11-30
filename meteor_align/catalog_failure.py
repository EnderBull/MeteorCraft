class CatalogSolveFailure(ValueError):
    """Failure with evidence from a specific phase of catalogue solving."""

    def __init__(self, message, *flags):
        super().__init__(message)
        self.flags = list(dict.fromkeys(flags))
