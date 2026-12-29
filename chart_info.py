"""
"ℹ️ Infos" button next to each dashboard chart: the method behind the chart and
how to read its scores. Shared by the Streamlit app and the static export.

Thresholds quoted here mirror data/cake_layers.json;
tests/test_chart_info.py fails if they drift apart.
"""

from html import escape

_LABELS = {"fr": ("Méthode", "Comment lire"), "en": ("Method", "How to read")}

INFO: dict[str, dict] = {
    # -- AI layer cake ---------------------------------------------------------
    "cake": {
        "title": "Le gâteau de l'IA",
        "method": [
            "Cinq couches, de bas en haut : énergie, puces, infrastructure, modèles, applications. Groq attribue à chaque article de 0 à 3 couches.",
            "Une flèche est un mouvement inter-couches : un acteur entre dans une couche où il n'était pas encore actif. Son origine est la couche d'attache de l'acteur la plus proche de la cible. Seuls les 12 meilleurs scores de la période sont dessinés.",
            "Jauge rouge : z-score de rareté de la couche, ramené entre 0 (z ≤ 0) et 1 (z ≥ 3). Le z-score compare le solde « tension − détente » des articles sur 7 jours aux 90 jours précédents de la même couche.",
            "Courbe bleue et pourcentage : panier boursier équipondéré de la couche sur la période. Courbe jaune (Modèles) : indice du prix des tokens en sortie (médiane des 20 modèles payants les plus utilisés sur OpenRouter). Chaque courbe a sa propre échelle.",
            "Signaux forts : histoires chaudes concentrées sur une couche, et mouvements dont le score atteint 5. "
            "Les mouvements majeurs viennent en premier, puis les histoires les plus actives sur la période ; "
            "le reste est replié sous « Voir les autres ».",
        ],
        "reading": [
            "Flèche pleine = descente : l'acteur sécurise un approvisionnement en amont. Flèche pointillée = montée : il conquiert un débouché en aval.",
            "Plus la flèche est épaisse, plus le score est élevé. Le détail du score est dans les fiches événements.",
            "Jauge remplie à moitié = z de 1,5, le seuil à partir duquel la tension est inhabituelle pour cette couche. Une jauge en pointillés indique une normale en reconstruction : les sources de la couche ont changé, la lecture est moins fiable pendant 30 jours.",
            "« Goulot signalé » = couche au z le plus haut, au-dessus de z = 1,5 pendant 3 jours. « Goulot confirmé » = un signal de prix de la même couche va dans le même sens sur 30 jours (panier à +5 points contre QQQ, électricité à +10 %, hausse du GPU-heure ou des tokens selon la couche). La couche Applications n'a pas de signal de prix fiable : elle peut être signalée, pas confirmée.",
            "Un z élevé traduit un discours de pénurie dans la presse. Il ne mesure pas directement l'offre et la demande, d'où la confirmation par les prix.",
            "Le nombre d'articles mesure l'attention médiatique, pas l'importance réelle d'une couche.",
        ],
    },
    "cake_counts": {
        "title": "Articles par couche",
        "method": [
            "Groq attribue à chaque article de 0 à 3 couches : énergie, puces, infrastructure, modèles, applications.",
            "La barre est proportionnelle au nombre d'articles de la couche, sur la période sélectionnée.",
        ],
        "reading": [
            "Un article peut compter dans plusieurs couches : le total dépasse donc le nombre d'articles.",
            "C'est une mesure d'attention médiatique, qui dépend aussi du nombre de sources suivies pour chaque couche.",
        ],
    },
    "cake_events": {
        "title": "Score d'un mouvement",
        "method": [
            "Score = 10 × (0,35·D + 0,30·E + 0,35·W) × N, plafonné à 10.",
            "D, distance entre origine et cible : 1 couche = 0,40 · 2 = 0,60 · 3 = 0,85 · 4 = 1.",
            "E, engagement : annonce = 0,40 · contrat = 0,70 · mise en service = 1.",
            "W, poids de l'acteur entre 0 et 1 : taille 30 % (chiffre d'affaires, échelle log), influence 30 % (réaction boursière médiane autour de ses actualités), longévité 15 % (ancienneté, plafonnée à 15 ans), implantation 25 % (PageRank des co-mentions et des relations entre acteurs).",
            "N, nouveauté : ×1,2 si aucun mouvement n'a franchi ce couple origine → cible depuis 180 jours, sinon ×1.",
            "Un même mouvement est suivi sur 90 jours : son score monte quand il progresse d'annonce à contrat, puis à mise en service.",
        ],
        "reading": [
            "Score ≥ 7 : mouvement majeur (badge, alerte Telegram). Score ≥ 5 : signal fort. En dessous : à surveiller.",
            "« ≈ » devant le poids = estimation peu fiable : une composante manque ou l'influence n'a pas encore 3 observations. Le score est alors à prendre avec prudence.",
            "« Acteur à relire » : ses couches d'attache n'ont pas été vérifiées à la main, or elles déterminent l'origine et la distance.",
            "Gagnants, perdants et acteurs court-circuités sont extraits des articles par Groq : c'est une lecture de presse, pas une analyse financière.",
        ],
    },
    "matrix": {
        "title": "Mouvements origine → cible",
        "method": [
            "Chaque case compte les mouvements inter-couches apparus sur les 90 derniers jours : la ligne est la couche d'origine, la colonne la couche cible.",
            "Les boutons affichent le nombre de mouvements, la somme de leurs scores, ou l'écart de chacun avec les 90 jours précédents.",
            "La diagonale est vide : un mouvement change de couche par définition.",
        ],
        "reading": [
            "Les couches vont d'Énergie à Applications, en partant du coin bas-gauche. Les cases en bas à droite de la diagonale sont des montées (conquête d'un débouché), celles en haut à gauche des descentes (sécurisation d'un approvisionnement).",
            "Beaucoup de mouvements mais une somme de scores modeste : de petits acteurs ou de simples annonces. Peu de mouvements et une somme élevée : quelques opérations lourdes.",
            "En vue évolution, orange = plus que sur les 90 jours précédents, bleu = moins. Les premiers mois, l'historique est court et l'écart surestime la hausse.",
        ],
    },
    "value_staircase": {
        "title": "Valeur d'un MWh à chaque couche",
        "method": [
            "Chaque étage convertit un prix observable en dollars par MWh d'électricité au compteur, refroidissement et pertes compris (PUE).",
            "Énergie : prix de gros de l'électricité aux États-Unis.",
            "Puces : électricité + prix de l'accélérateur de référence (H100) réparti sur l'énergie consommée pendant sa durée de vie.",
            "Infrastructure : prix du GPU-heure ÷ énergie consommée en une heure.",
            "Modèles : prix du million de tokens de sortie ÷ énergie d'un million de tokens, pour un même modèle de référence (Llama 3.3 70B : prix OpenRouter, énergie mesurée par ML.ENERGY sur H100). Ne compte que l'inférence, pas l'entraînement.",
            "Applications : revenu mensuel moyen par utilisateur ÷ énergie consommée par utilisateur, gratuits compris (ils consomment sans payer). Revenu moyen = parts des formules gratuite / payantes × leurs prix, pour ChatGPT et Claude, pondéré par leur nombre d'utilisateurs ; usage moyen ≈ 110 messages par mois (OpenAI).",
            "Valeur ajoutée = prix de l'étage − prix de l'étage inférieur. Multiplicateur = prix de l'étage ÷ prix de l'étage inférieur.",
        ],
        "reading": [
            "L'échelle est logarithmique : une marche de même hauteur correspond au même multiplicateur.",
            "▼ en rouge = valeur ajoutée négative : la couche vend sous le coût des couches inférieures. C'est un signal de marge comprimée ou de subvention, pas une erreur.",
            "« ≈ » et barre claire = estimation. Les étages Modèles et Applications sont toujours des estimations très incertaines : l'énergie par token varie fortement avec le modèle et la taille des lots, et la couche Modèles changerait nettement de niveau avec un autre modèle de référence. Retiens l'ordre de grandeur, pas le chiffre.",
            "La vue évolution suit la valeur ajoutée de chaque étage, mois par mois.",
        ],
    },
    # -- Generic charts ---------------------------------------------------------
    "globe": {
        "title": "Couverture mondiale",
        "method": [
            "Chaque pays est coloré selon le nombre d'articles qui lui sont rattachés sur la période sélectionnée.",
            "Le pays d'un article est celui identifié par Groq à partir de son contenu. Les articles sans pays précis (« Global ») n'apparaissent pas.",
        ],
        "reading": [
            "L'intensité de la couleur suit le nombre d'articles rattachés au pays.",
            "Cela reflète aussi le choix des sources suivies : un pays peu coloré n'est pas forcément peu actif.",
            "Un clic sur un pays filtre les articles affichés plus bas.",
        ],
    },
    "categories": {
        "title": "Répartition par catégorie",
        "method": [
            "Groq classe chaque article dans une seule catégorie.",
            "Les barres donnent le nombre d'articles par catégorie sur la période sélectionnée, et leur part du total.",
        ],
        "reading": [
            "La catégorie dominante indique ce dont parlent le plus les sources suivies, pas ce qui compte le plus.",
        ],
    },
    "story_cloud": {
        "title": "Nuage d'histoires",
        "method": [
            "Une histoire regroupe les articles des 30 derniers jours qui parlent d'un même sujet (événement, acteur ou problématique), identifié par Groq.",
            "Il faut au moins 3 articles de 2 sources différentes. Seules les histoires qui ont de l'actualité aujourd'hui apparaissent dans le nuage.",
        ],
        "reading": [
            "Taille et couleur suivent le nombre d'articles du jour, indiqué en exposant. La plus active est au centre.",
            "L'échelle est relative aux histoires du jour : un mot très gros un jour calme peut représenter peu d'articles.",
            "🌋 = au moins 5 articles aujourd'hui sur cette histoire.",
        ],
    },
    # -- "Who really invests in AI?" (English, like the tabs) -------------------
    "company_valuations": {
        "lang": "en",
        "title": "Most valuable AI model makers",
        "method": [
            "Companies that develop their own frontier AI models. Nvidia, TSMC and Apple are excluded.",
            "Listed companies: stock market capitalisation (companiesmarketcap.com). Private companies: post-money valuation of the latest closed funding round, each with its own source.",
        ],
        "reading": [
            "The figure is the value of the whole company, including non-AI businesses: it overstates the AI share of the tech giants.",
            "Market caps move daily, while a private valuation is frozen at its last round, so the two are not strictly comparable.",
            "Hatched bars and “≈” mark low-confidence figures.",
        ],
    },
    "company_revenues": {
        "lang": "en",
        "title": "Revenue of the AI model makers",
        "method": [
            "Revenue over the last 12 months, for the same companies as the Valuations tab. Companies with no known figure are left out.",
            "Listed companies: companiesmarketcap.com, or Yahoo Finance when it has no 12-month figure. Private companies: audited filings when available, otherwise press reports. Annualised run-rates are never used.",
        ],
        "reading": [
            "Whole-company revenue: for the tech giants, most of it does not come from AI.",
            "Compare with the Valuations tab to see how much future growth the market is pricing in.",
            "Hatched bars and “≈” mark press-reported, unaudited figures.",
        ],
    },
    "datacenter_cost": {
        "lang": "en",
        "title": "Most expensive AI data centers",
        "method": [
            "Capital cost (chips, buildings, equipment) of the capacity already running at each site, in 2025 dollars. Source: Epoch AI, “AI data centers” (CC BY 4.0).",
            "Epoch AI estimates each site's power from satellite images, permits and company statements, then applies a general cost per watt. Refreshed monthly.",
        ],
        "reading": [
            "This is money already turned into working data centers, not an announcement. It is modelled, not taken from company accounts.",
            "Epoch AI expects its cost estimates to be within a factor of 1.6 of the real figure 80% of the time: small gaps between bars mean little.",
            "Not a census: 101 sites, about 44% of world AI computing capacity (December 2026), with better coverage in the US.",
        ],
    },
    "datacenter_compute": {
        "lang": "en",
        "title": "Most powerful AI data centers",
        "method": [
            "Computing capacity already running at each site, converted into the number of Nvidia H100 chips with the same theoretical peak performance. Source: Epoch AI, “AI data centers” (CC BY 4.0).",
            "Based on reported chip counts when available, otherwise on the site's power and its most likely chips. Refreshed monthly.",
        ],
        "reading": [
            "Compare with the Data centers tab: more compute for the same cost means newer or more efficient chips.",
            "Epoch AI expects these estimates to be within a factor of 1.5 of the real figure 80% of the time. Practical performance is typically 20% to 50% of the peak.",
            "Not a census: smaller sites and many outside the US are missing.",
        ],
    },
    "datacenter_pipeline": {
        "lang": "en",
        "title": "Largest AI data centers once complete",
        "method": [
            "Total facility power (chips, cooling and other overhead) at the last step of each site's timeline, whether already running or planned. Source: Epoch AI, “AI data centers” (CC BY 4.0).",
            "Planned sites are included only if they are under construction and likely to be finished. Refreshed monthly.",
        ],
        "reading": [
            "Hover over a bar to see how much is running today and when the site should reach full size.",
            "Future capacity is a projection: plans can be delayed, reduced or cancelled.",
            "For scale, 1,000 MW running non-stop is roughly the output of one large nuclear reactor.",
        ],
    },
}

INFO_CSS = """
<style>
  .chart-info { font-family:'DM Mono', ui-monospace, Menlo, Consolas, monospace; margin:6px 8px; }
  .chart-info summary { display:inline-block; cursor:pointer; list-style:none; font-size:11px; color:#c8d4ec;
    background:#0c1222; border:1px solid #1a2540; border-radius:6px; padding:3px 9px; }
  .chart-info summary::-webkit-details-marker { display:none; }
  .chart-info summary:hover, .chart-info[open] summary { border-color:#4488ff; color:#e8eef8; }
  .chart-info summary:focus-visible { outline:2px solid #4488ff; outline-offset:2px; }
  .chart-info__body { margin-top:6px; padding:10px 14px; background:#0c1222; border:1px solid #1a2540;
    border-radius:8px; font-size:12px; line-height:1.6; color:#c8d4ec; }
  .chart-info__body h4 { margin:8px 0 2px; font-size:12px; font-weight:600; color:#e8eef8; }
  .chart-info__body h4:first-child { margin-top:0; }
  .chart-info__body ul { margin:0; padding-left:18px; }
</style>"""


def _sections(key: str) -> tuple[str, str, list[str], str, list[str]]:
    entry = INFO[key]
    method_label, reading_label = _LABELS[entry.get("lang", "fr")]
    return entry["title"], method_label, entry["method"], reading_label, entry["reading"]


def info_html(key: str) -> str:
    """Collapsible button and panel, without JS (static export and HTML blocks).
    The page must include INFO_CSS once."""
    _, method_label, method, reading_label, reading = _sections(key)

    def items(lines: list[str]) -> str:
        return "".join(f"<li>{escape(line)}</li>" for line in lines)

    return (f'<details class="chart-info"><summary>ℹ️ Infos</summary><div class="chart-info__body">'
            f"<h4>{method_label}</h4><ul>{items(method)}</ul>"
            f"<h4>{reading_label}</h4><ul>{items(reading)}</ul></div></details>")


def info_markdown(key: str) -> str:
    """Panel content as Streamlit markdown. `$` is escaped: Streamlit reads it as LaTeX."""
    title, method_label, method, reading_label, reading = _sections(key)

    def items(lines: list[str]) -> str:
        return "\n".join(f"- {line}" for line in lines)

    text = f"##### {title}\n\n**{method_label}**\n\n{items(method)}\n\n**{reading_label}**\n\n{items(reading)}"
    return text.replace("$", r"\$")


def st_info(key: str) -> None:
    """The same button in Streamlit, as a native popover."""
    import streamlit as st
    with st.popover("ℹ️ Infos"):
        st.markdown(info_markdown(key))
