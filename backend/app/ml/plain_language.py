"""Plain-language explanation of a result, written for the patient rather than the clinician.

The clinical card speaks in Cobb bands and Kellgren-Lawrence grades. This module says the same
thing in everyday words: what was looked at, what was found, what that usually means, how far the
computer can be trusted, and what to do next. It never adds a claim the report does not make.
"""

from __future__ import annotations

SPINE_MEANING = {
    "normal": (
        "The spine is essentially straight. A sideways curve under 10 degrees is considered normal "
        "and is not scoliosis."
    ),
    "mild": (
        "This is a mild sideways curve. Mild curves usually cause no problems; in children and "
        "teenagers they are checked again every few months because a curve can grow as the child grows."
    ),
    "moderate": (
        "This is a moderate sideways curve. In a child or teenager who is still growing, curves of "
        "this size are often treated with a brace to stop them getting bigger. In adults they are "
        "usually monitored and managed with exercise and physiotherapy."
    ),
    "severe": (
        "This is a large sideways curve. Curves of this size should be seen by a spine specialist "
        "soon. Surgery is one of the options a specialist may discuss, especially if the curve is "
        "getting worse."
    ),
}

KNEE_MEANING = {
    "kl0": "The knee joint looks healthy. There are no signs of osteoarthritis (wear of the joint) on this X-ray.",
    "kl1": (
        "There are very slight changes that might be the earliest sign of wear, but they are too small "
        "to call osteoarthritis. Many healthy knees look like this."
    ),
    "kl2": (
        "There are early signs of osteoarthritis: small bony growths at the edge of the joint. The "
        "space between the bones is still largely preserved. This is the mildest stage that doctors "
        "call definite osteoarthritis."
    ),
    "kl3": (
        "There are clear signs of moderate osteoarthritis: several bony growths and a clearly "
        "narrowed gap between the bones, which means the cartilage cushion has thinned."
    ),
    "kl4": (
        "There are signs of severe osteoarthritis: large bony growths and very little gap left between "
        "the bones, which means most of the cartilage cushion is worn away."
    ),
}

SPINE_NEXT = {
    "normal": "No treatment is needed for the spine on the basis of this picture. See a doctor if there is pain or a visible change in posture.",
    "mild": "Show this result to a doctor. They will usually suggest a follow-up X-ray in a few months rather than treatment.",
    "moderate": "Book an appointment with an orthopaedic doctor. Take the original X-ray with you so the angle can be measured properly.",
    "severe": "See an orthopaedic or spine specialist soon and take the original X-ray with you.",
}

KNEE_NEXT = {
    "kl0": "No treatment is needed on the basis of this picture. If the knee hurts, a doctor should still examine it, because not every knee problem shows on an X-ray.",
    "kl1": "Nothing needs to be done on the basis of this picture alone. Staying active and keeping a healthy weight protects the joint.",
    "kl2": "Show this result to a doctor. Exercise to strengthen the thigh muscles, weight control and physiotherapy are the usual first steps.",
    "kl3": "Book an appointment with an orthopaedic doctor to discuss physiotherapy, pain relief and other treatment options.",
    "kl4": "See an orthopaedic specialist. At this stage they will discuss all options, which can include joint replacement.",
}


def _percent(value) -> str | None:
    return f"{float(value) * 100:.0f}%" if isinstance(value, (int, float)) else None


def explain(*, region: str, grade_code: str, cobb: dict | None, clinical: dict | None, screening: dict | None) -> dict:
    """Return {headline, points:[{title, text}], next_step} for the report."""
    accuracy = (clinical or {}).get("held_out_accuracy") or {}
    points: list[dict] = []

    if region == "spine":
        angle = (cobb or {}).get("angle_deg")
        headline = {
            "normal": "No scoliosis found",
            "mild": "A mild sideways curve of the spine",
            "moderate": "A moderate sideways curve of the spine",
            "severe": "A large sideways curve of the spine",
        }.get(grade_code, "Spine result")
        points.append({"title": "What was looked at", "text": "A front-view X-ray of the spine."})
        if angle is not None:
            points.append({
                "title": "What was measured",
                "text": (
                    f"The spine bends sideways by about {angle:.0f} degrees (this is called the Cobb angle). "
                    "Under 10 is normal, 10 to 25 is mild, 25 to 40 is moderate and 40 or more is severe."
                ),
            })
        points.append({"title": "What it means", "text": SPINE_MEANING.get(grade_code, "")})
        if screening and screening.get("predicted_code") == "spondylolisthesis":
            points.append({
                "title": "Something else to check",
                "text": "The picture also suggests that one of the spine bones may have slipped forward "
                        "(spondylolisthesis). A doctor should check this with a side-view X-ray.",
            })
        band = _percent(accuracy.get("band_from_angle"))
        mae = accuracy.get("angle_mae_deg")
        trust = "This is a computer estimate, not a diagnosis."
        if band and mae is not None:
            trust += (
                f" On test X-rays the computer chose the right severity band about {band} of the time and "
                f"its angle was off by about {mae:.0f} degrees on average. It was trained on computer-generated "
                "X-rays, so a doctor must measure the angle on the original film before any decision."
            )
        points.append({"title": "How much to trust it", "text": trust})
        next_step = SPINE_NEXT.get(grade_code, "Show this result to a doctor.")
    else:
        oa_present = (clinical or {}).get("oa_present")
        headline = {
            "kl0": "No osteoarthritis seen",
            "kl1": "No definite osteoarthritis",
            "kl2": "Early (mild) knee osteoarthritis",
            "kl3": "Moderate knee osteoarthritis",
            "kl4": "Severe knee osteoarthritis",
        }.get(grade_code, "Knee result")
        points.append({"title": "What was looked at", "text": "A front-view X-ray of the knee joint."})
        points.append({"title": "What it means", "text": KNEE_MEANING.get(grade_code, "")})
        detect, exact = _percent(accuracy.get("oa_detection")), _percent(accuracy.get("exact_grade"))
        trust = "This is a computer estimate, not a diagnosis."
        if detect and exact:
            trust += (
                f" On test X-rays the computer was right about whether osteoarthritis is present about {detect} "
                f"of the time, and about the exact stage about {exact} of the time. When it is wrong about the "
                "stage it is almost always off by just one step. "
                + ("So 'osteoarthritis is present' is fairly reliable; the exact stage is a guide."
                   if oa_present else
                   "So 'no definite osteoarthritis' is fairly reliable; the exact stage is a guide.")
            )
        points.append({"title": "How much to trust it", "text": trust})
        next_step = KNEE_NEXT.get(grade_code, "Show this result to a doctor.")

    return {
        "headline": headline,
        "points": [p for p in points if p["text"]],
        "next_step": next_step,
        "reminder": "Only a doctor who examines you and looks at the original X-ray can make a diagnosis.",
    }
