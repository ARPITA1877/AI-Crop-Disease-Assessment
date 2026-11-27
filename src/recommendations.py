"""Disease information and general management advice.

IMPORTANT: this is a small, general-purpose knowledge base for education and
demonstration. It contains no pesticide names or doses. Real treatment decisions
must follow local agricultural-extension advice and product labels.
"""

DISCLAIMER = (
    "General educational guidance only. Confirm the diagnosis with a plant pathologist or your "
    "local agricultural extension office, and follow local regulations and product labels "
    "before applying any treatment."
)

# Order matters: more specific keywords come first.
_KB = [
    {
        "keywords": ["northern leaf blight"],
        "name": "Northern leaf blight (maize)",
        "summary": "A fungal disease causing long, cigar-shaped grey-green to tan lesions on maize leaves.",
        "conditions": "Favoured by moderate temperatures, prolonged leaf wetness and humid weather.",
        "management": ["Scout fields regularly, starting before tasselling.",
                       "Consider locally recommended fungicides if disease reaches leaves above the ear early in the season."],
        "prevention": ["Grow resistant hybrids where available.", "Rotate crops and manage infected residue."],
    },
    {
        "keywords": ["gray leaf spot", "grey leaf spot", "cercospora"],
        "name": "Gray / Cercospora leaf spot",
        "summary": "A fungal leaf disease producing narrow, rectangular grey to tan lesions that follow the leaf veins.",
        "conditions": "Favoured by warm, humid weather and long periods of leaf wetness; survives on crop residue.",
        "management": ["Scout lower leaves first and monitor spread upward.",
                       "Use locally recommended fungicides if pressure is high."],
        "prevention": ["Rotate with non-host crops.", "Manage residue (tillage) and choose tolerant varieties."],
    },
    {
        "keywords": ["late blight"],
        "name": "Late blight",
        "summary": "A water-mould disease (Phytophthora infestans) of tomato and potato causing water-soaked, rapidly expanding dark lesions, sometimes with pale fuzzy growth underneath leaves.",
        "conditions": "Favoured by cool, wet and humid weather; it can spread very quickly.",
        "management": ["Remove and destroy badly infected plants and debris where practical.",
                       "Avoid overhead irrigation and keep foliage dry.",
                       "Follow local advisories for protective fungicide programmes."],
        "prevention": ["Plant certified disease-free seed/tubers.", "Use resistant varieties where available.",
                       "Destroy volunteer plants and cull piles; allow good air movement between plants."],
    },
    {
        "keywords": ["early blight"],
        "name": "Early blight",
        "summary": "A fungal disease (Alternaria) producing brown spots with concentric rings, usually on older leaves first.",
        "conditions": "Favoured by warm weather with alternating wet and dry periods and by stressed or nutrient-poor plants.",
        "management": ["Remove heavily affected lower leaves.", "Water at the base of plants, not on foliage.",
                       "Use locally recommended fungicides if disease progresses."],
        "prevention": ["Rotate crops (2+ years away from tomato/potato).", "Mulch to reduce soil splash; keep plants well fed and watered."],
    },
    {
        "keywords": ["powdery mildew"],
        "name": "Powdery mildew",
        "summary": "A fungal disease forming white, powdery growth on leaf surfaces; leaves may yellow, curl and drop.",
        "conditions": "Favoured by moderate temperatures, high humidity and dense canopies; free water on leaves is not required.",
        "management": ["Prune to improve airflow.", "Remove severely affected leaves.", "Use locally recommended fungicides early if needed."],
        "prevention": ["Choose resistant varieties.", "Avoid excessive nitrogen and overcrowding."],
    },
    {
        "keywords": ["downy mildew"],
        "name": "Downy mildew",
        "summary": "An oomycete disease causing yellow, angular patches on the upper leaf surface with downy growth underneath.",
        "conditions": "Favoured by cool, humid weather and prolonged leaf wetness.",
        "management": ["Improve airflow and reduce leaf wetness.", "Remove infected leaves; follow local fungicide advice."],
        "prevention": ["Use resistant varieties and certified seed.", "Water in the morning and avoid overhead irrigation."],
    },
    {
        "keywords": ["rust"],
        "name": "Rust",
        "summary": "A fungal disease producing orange, yellow or brown powdery pustules, mostly on the underside of leaves.",
        "conditions": "Favoured by humid conditions and leaf wetness; spores spread by wind.",
        "management": ["Remove badly affected leaves where practical.", "Follow local fungicide recommendations if pressure is high."],
        "prevention": ["Use resistant varieties.", "Remove alternate host plants where relevant (e.g. nearby junipers for apple/cedar rust)."],
    },
    {
        "keywords": ["scab"],
        "name": "Scab",
        "summary": "A fungal disease (e.g. apple scab) causing olive-green to brown, velvety or scabby spots on leaves and fruit.",
        "conditions": "Favoured by cool, wet spring weather.",
        "management": ["Rake and remove fallen leaves to reduce overwintering inoculum.",
                       "Time protective sprays using local disease-forecast advice."],
        "prevention": ["Plant scab-resistant cultivars.", "Prune for open canopies that dry quickly."],
    },
    {
        "keywords": ["black rot"],
        "name": "Black rot",
        "summary": "A fungal disease causing brown circular leaf lesions with dark margins and shrivelled, blackened fruit (mummies).",
        "conditions": "Favoured by warm, wet weather; the fungus overwinters on mummified fruit and infected wood.",
        "management": ["Remove mummified fruit and infected canes/branches.", "Follow local fungicide timing advice."],
        "prevention": ["Maintain open canopies for fast drying.", "Practise good vineyard/orchard sanitation."],
    },
    {
        "keywords": ["black measles", "esca"],
        "name": "Esca (black measles)",
        "summary": "A chronic grapevine trunk disease causing tiger-stripe leaf symptoms and spotted fruit.",
        "conditions": "Associated with wood-infecting fungi that enter through pruning wounds; stress can worsen symptoms.",
        "management": ["No curative treatment is known.", "Prune out affected wood in dry weather and remove it from the vineyard."],
        "prevention": ["Protect pruning wounds and avoid large cuts.", "Use clean planting material."],
    },
    {
        "keywords": ["bacterial spot"],
        "name": "Bacterial spot",
        "summary": "A bacterial disease producing small, dark, water-soaked leaf spots, sometimes with yellow halos, and fruit blemishes.",
        "conditions": "Favoured by warm, wet weather and splashing water; spreads on seed, tools and wet foliage.",
        "management": ["Avoid handling plants when foliage is wet.", "Remove severely infected plants.",
                       "Copper-based products give limited protection; follow local label guidance."],
        "prevention": ["Use clean seed and transplants.", "Rotate crops and avoid overhead irrigation."],
    },
    {
        "keywords": ["septoria"],
        "name": "Septoria leaf spot",
        "summary": "A fungal disease causing many small circular spots with dark borders and grey centres, starting on lower leaves.",
        "conditions": "Favoured by wet, humid weather and leaf wetness; survives on crop debris.",
        "management": ["Remove infected lower leaves.", "Keep foliage dry and follow local fungicide advice."],
        "prevention": ["Rotate crops and clear plant debris.", "Mulch to limit soil splash."],
    },
    {
        "keywords": ["leaf mold", "mold leaf", "leaf mould"],
        "name": "Leaf mould (tomato)",
        "summary": "A fungal disease causing pale yellow patches on the upper leaf surface with olive-green to grey velvety growth underneath.",
        "conditions": "Favoured by high humidity, especially in greenhouses and poorly ventilated tunnels.",
        "management": ["Increase ventilation and lower humidity.", "Remove affected leaves; follow local fungicide advice."],
        "prevention": ["Use resistant varieties.", "Space plants widely and avoid wetting foliage."],
    },
    {
        "keywords": ["target spot"],
        "name": "Target spot",
        "summary": "A fungal disease producing brown lesions with concentric rings on leaves and sometimes fruit.",
        "conditions": "Favoured by warm, humid conditions and prolonged leaf wetness.",
        "management": ["Remove affected leaves and improve airflow.", "Follow local fungicide advice if disease spreads."],
        "prevention": ["Rotate crops and manage residue.", "Avoid overhead irrigation."],
    },
    {
        "keywords": ["mosaic", "virus", "curl"],
        "name": "Viral disease (mosaic / leaf curl / yellowing)",
        "summary": "Plant viruses cause mottled or mosaic leaf patterns, curling, yellowing and stunting.",
        "conditions": "Spread by insect vectors (e.g. aphids, whiteflies), infected seed or contaminated tools/hands depending on the virus.",
        "management": ["There is no cure: remove and destroy infected plants.", "Control insect vectors and weeds that harbour virus.",
                       "Disinfect tools and wash hands after handling infected plants."],
        "prevention": ["Use virus-free seed/transplants and resistant varieties.", "Use insect-proof nets where practical."],
    },
    {
        "keywords": ["spider mite", "mite"],
        "name": "Spider mite damage",
        "summary": "Tiny mites cause fine stippling, bronzing and sometimes fine webbing on leaves.",
        "conditions": "Favoured by hot, dry weather and dusty or water-stressed plants.",
        "management": ["Wash leaves with water where practical.", "Conserve natural enemies; use locally approved miticides only if needed."],
        "prevention": ["Avoid drought stress and dust.", "Monitor undersides of leaves regularly."],
    },
    {
        "keywords": ["greening", "huanglongbing", "haunglongbing"],
        "name": "Citrus greening (Huanglongbing)",
        "summary": "A serious bacterial disease of citrus causing blotchy mottling of leaves and misshapen, bitter fruit.",
        "conditions": "Spread by the Asian citrus psyllid and infected planting material.",
        "management": ["No cure is available.", "Contact your agricultural authority: removal of infected trees and vector control are usually required."],
        "prevention": ["Plant certified disease-free nursery stock.", "Monitor and control psyllids."],
    },
    {
        "keywords": ["leaf scorch"],
        "name": "Leaf scorch",
        "summary": "Symptoms include dark purple-brown spots or browning along leaf margins, caused by fungi or by environmental stress depending on the crop.",
        "conditions": "Fungal forms are favoured by warm, wet weather; stress forms by heat, drought or root problems.",
        "management": ["Check whether symptoms are fungal or stress-related.", "Remove affected leaves; keep irrigation consistent."],
        "prevention": ["Use resistant varieties and avoid overcrowding.", "Maintain good soil moisture management."],
    },
    {
        "keywords": ["leaf spot", "blight"],
        "name": "Leaf spot / blight",
        "summary": "A general term for fungal or bacterial diseases that produce spots or blighted patches on leaves.",
        "conditions": "Most are favoured by warm, humid weather and prolonged leaf wetness.",
        "management": ["Remove affected leaves and debris.", "Avoid overhead irrigation.", "Seek local advice on the exact pathogen before treating."],
        "prevention": ["Rotate crops and use clean seed.", "Space plants for airflow."],
    },
]

_HEALTHY = {
    "name": "Healthy leaf",
    "summary": "The image resembles healthy leaves in the training data. This does not rule out a disease that has not yet produced visible symptoms.",
    "conditions": "",
    "management": ["Continue routine scouting of the crop.", "Keep monitoring weather and field conditions."],
    "prevention": ["Maintain good irrigation, nutrition and sanitation practices."],
}

_GENERIC = {
    "name": "No stored information for this label",
    "summary": "This application has no specific notes for this class.",
    "conditions": "",
    "management": ["Consult a local agricultural extension officer or plant pathologist to confirm the diagnosis.",
                   "Isolate or monitor affected plants and avoid spreading material between fields."],
    "prevention": ["Use clean seed, rotate crops and keep foliage dry where possible."],
}


def parse_label(label):
    """Split a class label into (crop, disease). Handles PlantVillage and PlantDoc styles."""
    text = str(label).strip()
    if "___" in text:
        crop, disease = text.split("___", 1)
    else:
        tokens = text.split()
        if not tokens:
            return "Unknown", "Unknown"
        crop, disease = tokens[0], " ".join(tokens[1:])
    crop = crop.replace("_", " ").strip()
    crop = (crop[:1].upper() + crop[1:]) or "Unknown"
    disease = disease.replace("_", " ").strip() or "Unspecified"
    return crop, disease


def is_healthy(label):
    return "healthy" in str(label).lower()


def get_info(label):
    """Return an info dict (name, summary, conditions, management, prevention, matched)."""
    text = str(label).lower().replace("_", " ")
    if is_healthy(label):
        info = dict(_HEALTHY, matched=True)
    else:
        info = None
        for entry in _KB:
            if any(k in text for k in entry["keywords"]):
                info = dict(entry, matched=True)
                break
        if info is None:
            info = dict(_GENERIC, matched=False)
    info.pop("keywords", None)
    info["disclaimer"] = DISCLAIMER
    return info


_SEVERITY_ADVICE = {
    "Negligible": "Lesion area is very small. Keep monitoring; no action may be needed beyond routine scouting.",
    "Low": "Mild symptoms. Remove affected leaves where practical and re-inspect in a few days.",
    "Moderate": "Noticeable damage. Review the management options for the specific disease and inspect neighbouring plants.",
    "High": "Extensive damage on this leaf. Inspect the wider crop promptly and seek local advice on control measures.",
    "Very high": "Most of the leaf is affected. Treat this as an urgent signal to check the field and consult local experts.",
}


def severity_advice(category):
    return _SEVERITY_ADVICE.get(category, "Consult a local expert to interpret this value.")


def risk_advice(label):
    """Generic monitoring advice keyed on the wording of the predicted risk category."""
    text = str(label).lower()
    if any(w in text for w in ("high", "severe", "critical")):
        return ["Inspect plants more frequently, especially the underside of leaves.",
                "Review preventive measures recommended locally for your crop.",
                "Reduce leaf wetness where possible (irrigation timing, airflow)."]
    if any(w in text for w in ("medium", "moderate")):
        return ["Continue regular scouting and keep records of conditions.",
                "Be ready to act if symptoms appear or conditions worsen."]
    if "low" in text:
        return ["Conditions look less favourable for disease, but keep routine scouting."]
    return ["Use this as one input alongside field scouting and local advisories."]
