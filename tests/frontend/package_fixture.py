"""Read and write the portable document used by desktop test fixtures."""

from tempfile import TemporaryDirectory

from meteorcraft_ui.application.project_package import read_document as read_project, write_package


def write_project(path, document, files_dir=None):
    if files_dir is not None:
        write_package(path, document, files_dir)
    else:
        with TemporaryDirectory(dir=path.parent) as empty:
            write_package(path, document, empty)
