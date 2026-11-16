"""Turns "this upload will not be graded" into an explanation a person can act on.

Every refusal carries a machine-readable `reason`, a short `title` saying what the picture
appears to be, and a `message` saying why it was not analysed and what to upload instead.

    reason               when
    -------------------  -----------------------------------------------------------------
    unreadable           too small, blank, almost black or washed out
    multiple_images      several radiographs side by side in one picture
    not_radiograph       an ordinary photo, a document, a chart or a screenshot
    other_modality       an MRI or CT image rather than a plain radiograph
    other_body_part      a radiograph of something other than the spine or knee
    unsupported_view     a spine film that is not a front view
    unclear_radiograph   looks like a spine/knee film but too unlike the training data to trust
    unsupported_anatomy  out of scope, and the describer could not name it
    region_mismatch      the manually selected region contradicts the image
    region_uncertain     the system cannot tell spine from knee reliably
"""

from __future__ import annotations

from .describer import Description
from .scope_gate import PHOTO_COLOURFULNESS, GateDecision, UnsupportedImageError

SCOPE = "OrthoScan analyses only front-view spine X-rays and knee X-rays"


def _capitalise(text: str) -> str:
    return text[:1].upper() + text[1:]


def unreadable(code: str, message: str) -> UnsupportedImageError:
    titles = {
        "too_small": "The image is too small to read",
        "blank": "Nothing is visible in this image",
        "too_dark": "The X-ray is too dark to read",
        "overexposed": "The image is washed out",
    }
    return UnsupportedImageError(
        "unreadable", None, message, title=titles.get(code, "The image cannot be read"), detail_code=code
    )


def multiple_images(count: int) -> UnsupportedImageError:
    return UnsupportedImageError(
        "multiple_images",
        None,
        f"This picture appears to contain {count} X-ray images side by side. Each X-ray has to be "
        "analysed on its own, otherwise the measurements would mix two different views. "
        "Crop the picture to a single X-ray (the front view for a spine) and upload that.",
        title=f"{count} X-rays in one picture",
    )


def spine_not_visible(decision: GateDecision | None) -> UnsupportedImageError:
    return UnsupportedImageError(
        "spine_not_visible",
        decision,
        "This was read as a spine X-ray, but the spinal column could not be found in it, so no "
        "measurement was made. The spine may be cut off, hidden by very dark or very bright exposure, "
        "shown from the side, or this may not be a spine X-ray at all. Upload a clear front view of the "
        "whole spine, from the neck down to the pelvis.",
        title="The spine is not clearly visible",
    )


def choose_knee(suggestions: list, decision: GateDecision | None, description: Description | None) -> UnsupportedImageError:
    error = UnsupportedImageError(
        "choose_knee",
        decision,
        f"This X-ray shows {len(suggestions)} knees. The knee network grades one knee at a time, "
        "framed around the joint. Choose which knee to analyse.",
        title="This X-ray shows more than one knee",
        description=description,
    )
    error.suggestions = suggestions
    return error


def out_of_scope(decision: GateDecision, description: Description | None) -> UnsupportedImageError:
    """The gate refused the image; say what it seems to be."""
    if description is None or not description.confident:
        # No confident name: fall back on the one cue that needs no model.
        if decision.colourfulness > PHOTO_COLOURFULNESS:
            return UnsupportedImageError(
                "not_radiograph",
                decision,
                f"This does not look like an X-ray - it looks like a colour photograph or graphic. {SCOPE}, "
                "so nothing was analysed.",
                title="This does not look like an X-ray",
                description=description,
            )
        guess = (
            f" It might be {description.name}, but the system is not sure."
            if description is not None and description.kind != "in_scope"
            else ""
        )
        return UnsupportedImageError(
            "unsupported_anatomy",
            decision,
            f"This image was not recognised as a spine or knee X-ray.{guess} {SCOPE}, so no report was "
            "produced. Upload a front view of the whole spine, or a front view of one knee.",
            title="Not recognised as a spine or knee X-ray",
            description=description,
        )

    name, kind = description.name, description.kind
    title = f"This looks like {name}"
    if kind == "not_medical":
        return UnsupportedImageError(
            "not_radiograph",
            decision,
            f"This looks like {name}, not an X-ray. {SCOPE}, so nothing was analysed.",
            title=f"{_capitalise(name)}, not an X-ray",
            description=description,
        )
    if kind == "other_modality":
        return UnsupportedImageError(
            "other_modality",
            decision,
            f"This looks like {name}. OrthoScan reads plain X-ray films only (a front view of the spine, "
            "or of a knee), so nothing was analysed.",
            title=title,
            description=description,
        )
    if kind == "other_xray":
        return UnsupportedImageError(
            "other_body_part",
            decision,
            f"This looks like {name}. {SCOPE}, so no report was produced for this image.",
            title=title,
            description=description,
        )
    if kind == "other_view":
        return UnsupportedImageError(
            "unsupported_view",
            decision,
            f"This looks like {name}. Scoliosis is measured on a front view of the whole spine "
            "(taken from the front or the back), so please upload that view instead.",
            title=title,
            description=description,
        )
    # It looks like the right kind of film, yet it is far from everything the networks have seen.
    extra = (
        " The knee network expects a front view of a single knee, framed around the joint."
        if description.label == "knee"
        else " The spine networks expect one complete front view, from the neck down to the pelvis."
    )
    return UnsupportedImageError(
        "unclear_radiograph",
        decision,
        f"This looks like {name}, but it is too different from the X-rays the system was trained on to "
        "give a result you could rely on. It may be cropped, rotated, annotated, very low in resolution, "
        f"or a photo of a screen.{extra} Upload the original, complete X-ray image.",
        title=f"{_capitalise(name)}, but not clear enough to analyse",
        description=description,
    )
