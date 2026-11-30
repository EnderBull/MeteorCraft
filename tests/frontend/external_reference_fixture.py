"""Small, verified external references shared by the desktop smoke tests."""
import numpy as np
import tifffile

from meteorcraft_ui.application import calibration_actions, reference_actions


def bind_external_reference(session, folder, model, icc):
    image = folder / "external.tif"
    pixels = np.full((384, 512, 4), (2200, 2200, 2200, 65535), np.uint16)
    pixels[-4:, :, 3] = 0
    tifffile.imwrite(image, pixels, photometric="rgb", extrasamples="unassalpha", iccprofile=icc)
    model_file = folder / "external-model.json"
    session._backend.save(model_file, model.to_json_payload())
    record = reference_actions.inspect_image(session, image)
    reference_actions.apply(session, calibration_actions.capture(session), record)
    captured = calibration_actions.capture(session)
    record, bound = reference_actions.inspect_model(session, captured, model_file)
    reference_actions.apply(session, captured, record, bound)
    session.save()
