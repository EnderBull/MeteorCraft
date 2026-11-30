"""Map measured export stages to one monotonic, estimated work percentage."""


class ExportProgress:
    def __init__(self, report):
        self.report = report
        self.value = 1

    def at(self, value, message):
        self.value = max(self.value, min(99, int(value)))
        self.report(self.value, 100, message)

    def __call__(self, message):
        self.at(self.value, message)


def stage(progress, value, message):
    if isinstance(progress, ExportProgress):
        progress.at(value, message)
    else:
        progress(message)


def portion(progress, start, end):
    if not isinstance(progress, ExportProgress):
        return progress
    return ExportProgress(lambda value, _, message:
                          progress.at(start + (end-start)*value/100, message))
