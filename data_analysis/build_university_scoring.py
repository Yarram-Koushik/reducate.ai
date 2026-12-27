"""Build and score 25 private universities in India for CodingPro AI Campus & Planto CoE fit."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

OUT_DIR = Path("deliverables")
FIG_DIR = OUT_DIR / "figures"

# Weights sum to 1.00 (score = weighted sum * 10 => max 100.0)
WEIGHTS = {
    "scale_score": 0.20,          # Total campus & B.Tech/BCA intake volume
    "whitespace_score": 0.20,     # State/city white-space for CodingPro ("1 college per state")
    "credibility_hunger_score": 0.20,  # NAAC/NIRF sweet spot: credible yet hungry for AI lift
    "economics_fit_score": 0.15,  # B.Tech tuition margin & ROI for zero-API-fee on-device labs
    "placement_urgency_score": 0.15,   # Need for AI labs, auto-grading & mock interviews
    "corridor_access_score": 0.10,     # Proximity to IT hiring & university cluster corridors
}

# Verified public institutional data (NAAC, NIRF, UGC status, approximate enrollment & tuition)
UNIVERSITIES = [
    {
        "University": "REVA University",
        "City": "Bengaluru",
        "State": "Karnataka",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A+",
        "NIRF_Rank_Band": "Engg 201-300 (2025)",
        "Approx_Students": 16000,
        "BTech_4Yr_Tuition_INR_L": 14.0,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "Offers B.Tech AI & DS; rapid expansion in Bengaluru tech corridor; strong need to out-compete Tier-1 peers on AI placements.",
        "scale_score": 8.5,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 9.5,
        "economics_fit_score": 9.0,
        "placement_urgency_score": 9.0,
        "corridor_access_score": 10.0,
        "Recommended_Product": "CodingPro AI Campus + Planto CoE",
    },
    {
        "University": "MIT-WPU (MIT World Peace University)",
        "City": "Pune",
        "State": "Maharashtra",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A",
        "NIRF_Rank_Band": "Engg 101-150 (2025)",
        "Approx_Students": 15000,
        "BTech_4Yr_Tuition_INR_L": 14.5,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "Offers B.Tech CSE (AI & DS) covering GenAI & MLOps; Pune IT hub; strong incentive to upgrade NAAC A -> A++ via AI campus.",
        "scale_score": 8.5,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 9.5,
        "economics_fit_score": 9.0,
        "placement_urgency_score": 8.5,
        "corridor_access_score": 10.0,
        "Recommended_Product": "CodingPro AI Campus + Planto CoE",
    },
    {
        "University": "Adamas University",
        "City": "Kolkata",
        "State": "West Bengal",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A",
        "NIRF_Rank_Band": "Unranked in Top 200",
        "Approx_Students": 23000,
        "BTech_4Yr_Tuition_INR_L": 7.8,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "23,000+ student footprint in Eastern India; offers B.Tech CSE AI/ML & DS at accessible fees where cloud AI APIs are cost-prohibitive.",
        "scale_score": 9.5,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 9.5,
        "economics_fit_score": 8.5,
        "placement_urgency_score": 9.5,
        "corridor_access_score": 8.5,
        "Recommended_Product": "CodingPro B.Tech + Planto On-Device Labs",
    },
    {
        "University": "Chitkara University",
        "City": "Rajpura (Chandigarh Belt)",
        "State": "Punjab",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A+",
        "NIRF_Rank_Band": "Overall 101-150 (2025)",
        "Approx_Students": 18500,
        "BTech_4Yr_Tuition_INR_L": 12.8,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "18,000+ students, industry-integrated B.Tech AI & DS; high placement-driven marketing in Punjab/Tricity.",
        "scale_score": 9.0,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 9.0,
        "economics_fit_score": 9.5,
        "placement_urgency_score": 8.5,
        "corridor_access_score": 8.5,
        "Recommended_Product": "Planto x HP CoE + CodingPro Placement AI",
    },
    {
        "University": "Graphic Era (Deemed to be University)",
        "City": "Dehradun",
        "State": "Uttarakhand",
        "UGC_Status": "Deemed-to-be",
        "NAAC_Grade": "A+",
        "NIRF_Rank_Band": "Engg Top 100 Band",
        "Approx_Students": 16000,
        "BTech_4Yr_Tuition_INR_L": 14.5,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "Flagship engineering brand in Uttarakhand with large CSE/AI cohorts; hungry to break into NIRF Top-50 via campus-wide AI tooling.",
        "scale_score": 8.5,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 9.0,
        "economics_fit_score": 9.0,
        "placement_urgency_score": 9.0,
        "corridor_access_score": 8.0,
        "Recommended_Product": "CodingPro AI Campus + Planto CoE",
    },
    {
        "University": "KL University (KLEF)",
        "City": "Guntur (Vijayawada)",
        "State": "Andhra Pradesh",
        "UGC_Status": "Deemed-to-be",
        "NAAC_Grade": "A++",
        "NIRF_Rank_Band": "Univ #26 / Overall #46 (2025)",
        "Approx_Students": 14000,
        "BTech_4Yr_Tuition_INR_L": 11.5,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "12,000+ UG engineering students with dedicated B.Tech AI & DS; strong project-based learning model ideal for 160-seat Planto CoE.",
        "scale_score": 8.5,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 8.0,
        "economics_fit_score": 9.5,
        "placement_urgency_score": 8.0,
        "corridor_access_score": 8.0,
        "Recommended_Product": "Planto x HP On-Device CoE",
    },
    {
        "University": "Chandigarh University (CU)",
        "City": "Gharuan (Mohali)",
        "State": "Punjab",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A+",
        "NIRF_Rank_Band": "Overall #26-32",
        "Approx_Students": 31000,
        "BTech_4Yr_Tuition_INR_L": 11.2,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "Massive 31,000+ campus scale; cloud AI subscriptions for all CSE/AI students would cost crores/yr vs ₹0/query on-device.",
        "scale_score": 10.0,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 7.5,
        "economics_fit_score": 9.5,
        "placement_urgency_score": 8.5,
        "corridor_access_score": 8.5,
        "Recommended_Product": "Planto x HP On-Device CoE (Enterprise Scale)",
    },
    {
        "University": "UPES",
        "City": "Dehradun",
        "State": "Uttarakhand",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A",
        "NIRF_Rank_Band": "Engg Top 100 Band",
        "Approx_Students": 19000,
        "BTech_4Yr_Tuition_INR_L": 16.5,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "19,000+ students across School of Computer Science & specialized schools; high tuition base supports flagship AI CoE.",
        "scale_score": 9.0,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 8.5,
        "economics_fit_score": 8.0,
        "placement_urgency_score": 8.0,
        "corridor_access_score": 8.0,
        "Recommended_Product": "Planto x HP On-Device CoE + CodingPro",
    },
    {
        "University": "Lovely Professional University (LPU)",
        "City": "Phagwara",
        "State": "Punjab",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A++",
        "NIRF_Rank_Band": "Engg #48 (2025)",
        "Approx_Students": 30000,
        "BTech_4Yr_Tuition_INR_L": 12.8,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "23,000+ UG engineering & 30,000+ total learners; massive scale where automated AI evaluation and mock interviews solve real faculty bottlenecks.",
        "scale_score": 10.0,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 7.0,
        "economics_fit_score": 9.0,
        "placement_urgency_score": 8.5,
        "corridor_access_score": 7.5,
        "Recommended_Product": "Planto CoE + CodingPro AI Interviewer",
    },
    {
        "University": "SRM University-AP",
        "City": "Amaravati",
        "State": "Andhra Pradesh",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A++",
        "NIRF_Rank_Band": "Emerging Campus (SRM Group)",
        "Approx_Students": 5500,
        "BTech_4Yr_Tuition_INR_L": 16.0,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "Research-intensive new campus in Amaravati capital region; active B.Tech CSE/AI focus with healthy per-student fee capacity.",
        "scale_score": 6.5,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 8.0,
        "economics_fit_score": 8.5,
        "placement_urgency_score": 8.0,
        "corridor_access_score": 8.0,
        "Recommended_Product": "Planto x HP CoE",
    },
    {
        "University": "Symbiosis International (SIT)",
        "City": "Pune",
        "State": "Maharashtra",
        "UGC_Status": "Deemed-to-be",
        "NAAC_Grade": "A++",
        "NIRF_Rank_Band": "Univ Top 40 / SIT Pune",
        "Approx_Students": 26700,
        "BTech_4Yr_Tuition_INR_L": 14.0,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "Multi-campus engineering presence (Pune, Nagpur, Hyderabad); strong corporate brand open to private on-device AI labs.",
        "scale_score": 8.5,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 7.0,
        "economics_fit_score": 9.0,
        "placement_urgency_score": 7.0,
        "corridor_access_score": 10.0,
        "Recommended_Product": "Planto x HP On-Device CoE",
    },
    {
        "University": "Amity University Raipur",
        "City": "Raipur",
        "State": "Chhattisgarh",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A",
        "NIRF_Rank_Band": "Unranked in Top 200",
        "Approx_Students": 3500,
        "BTech_4Yr_Tuition_INR_L": 6.0,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "First-mover opportunity in Chhattisgarh; moderate tuition makes CodingPro turnkey AI-enabled campus pitch highly compelling.",
        "scale_score": 5.5,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 9.5,
        "economics_fit_score": 8.5,
        "placement_urgency_score": 9.5,
        "corridor_access_score": 7.0,
        "Recommended_Product": "CodingPro AI Campus + B.Tech",
    },
    {
        "University": "PES University",
        "City": "Bengaluru",
        "State": "Karnataka",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A+",
        "NIRF_Rank_Band": "Engg Top 100 Band",
        "Approx_Students": 12000,
        "BTech_4Yr_Tuition_INR_L": 22.8,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "Premier Bengaluru engineering hub with strong AI/ML cohorts; very high open-quota tuition supports advanced Medhara/Z-Workstation research CoE.",
        "scale_score": 8.0,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 7.0,
        "economics_fit_score": 6.5,
        "placement_urgency_score": 7.0,
        "corridor_access_score": 10.0,
        "Recommended_Product": "Planto Z-Workstation Research CoE",
    },
    {
        "University": "Assam Don Bosco University",
        "City": "Guwahati",
        "State": "Assam",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A",
        "NIRF_Rank_Band": "Unranked in Top 200",
        "Approx_Students": 4000,
        "BTech_4Yr_Tuition_INR_L": 5.2,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "Anchor Northeast India opportunity; offline/low-bandwidth on-device AI matters hugely in regions with variable cloud latency.",
        "scale_score": 5.5,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 9.5,
        "economics_fit_score": 8.0,
        "placement_urgency_score": 9.5,
        "corridor_access_score": 6.5,
        "Recommended_Product": "CodingPro AI Campus (Northeast Flagship)",
    },
    {
        "University": "Galgotias University",
        "City": "Greater Noida",
        "State": "Uttar Pradesh",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A+",
        "NIRF_Rank_Band": "Engg 101-150 (2025)",
        "Approx_Students": 15000,
        "BTech_4Yr_Tuition_INR_L": 6.4,
        "CodingPro_State_Status": "Active State (Sanskriti in Mathura)",
        "Public_AI_Context": "9,800+ UG engineering students in NCR; huge intake at ₹6.4L total tuition needs scalable AI lab & placement automation.",
        "scale_score": 9.0,
        "whitespace_score": 5.0,
        "credibility_hunger_score": 9.0,
        "economics_fit_score": 9.0,
        "placement_urgency_score": 9.5,
        "corridor_access_score": 9.5,
        "Recommended_Product": "Planto CoE + CodingPro Placement AI",
    },
    {
        "University": "Sharda University",
        "City": "Greater Noida",
        "State": "Uttar Pradesh",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A+",
        "NIRF_Rank_Band": "Univ #87 / Engg 101-150",
        "Approx_Students": 19200,
        "BTech_4Yr_Tuition_INR_L": 11.8,
        "CodingPro_State_Status": "Active State (Sanskriti in Mathura)",
        "Public_AI_Context": "19,200+ students including large international cohort; strong NCR access and healthy fee capacity.",
        "scale_score": 9.0,
        "whitespace_score": 5.0,
        "credibility_hunger_score": 8.5,
        "economics_fit_score": 9.5,
        "placement_urgency_score": 8.5,
        "corridor_access_score": 9.5,
        "Recommended_Product": "Planto x HP CoE + CodingPro",
    },
    {
        "University": "SRM Institute of Science & Tech (SRMIST)",
        "City": "Chennai",
        "State": "Tamil Nadu",
        "UGC_Status": "Deemed-to-be",
        "NAAC_Grade": "A++",
        "NIRF_Rank_Band": "Engg #14 (2025)",
        "Approx_Students": 45000,
        "BTech_4Yr_Tuition_INR_L": 16.0,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "Top-15 NIRF giant with massive B.Tech AI&DS scale, though already saturated with Microsoft/IBM labs (lower turnkey urgency).",
        "scale_score": 10.0,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 5.5,
        "economics_fit_score": 8.0,
        "placement_urgency_score": 6.0,
        "corridor_access_score": 9.5,
        "Recommended_Product": "PlantoOS / Medhara Research License",
    },
    {
        "University": "VIT Vellore",
        "City": "Vellore",
        "State": "Tamil Nadu",
        "UGC_Status": "Deemed-to-be",
        "NAAC_Grade": "A++",
        "NIRF_Rank_Band": "Engg #16 (2025)",
        "Approx_Students": 40000,
        "BTech_4Yr_Tuition_INR_L": 8.0,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "Pioneer in B.Tech AI & DS at huge scale; strong internal infrastructure means CodingPro curriculum less needed than Planto edge labs.",
        "scale_score": 10.0,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 5.0,
        "economics_fit_score": 9.0,
        "placement_urgency_score": 5.5,
        "corridor_access_score": 8.5,
        "Recommended_Product": "Planto x HP On-Device Edge Lab",
    },
    {
        "University": "Mahindra University",
        "City": "Hyderabad",
        "State": "Telangana",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A++",
        "NIRF_Rank_Band": "Engg 101-150",
        "Approx_Students": 2500,
        "BTech_4Yr_Tuition_INR_L": 20.0,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "Boutique Hyderabad campus backed by Mahindra Group; high per-student spend and strong AI research appetite despite smaller enrollment.",
        "scale_score": 5.0,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 7.5,
        "economics_fit_score": 7.0,
        "placement_urgency_score": 7.0,
        "corridor_access_score": 10.0,
        "Recommended_Product": "Planto Z-Workstation CoE",
    },
    {
        "University": "Universal Ai University",
        "City": "Karjat (Mumbai MMR)",
        "State": "Maharashtra",
        "UGC_Status": "State Private",
        "NAAC_Grade": "Emerging (Newly Est.)",
        "NIRF_Rank_Band": "Unranked",
        "Approx_Students": 2000,
        "BTech_4Yr_Tuition_INR_L": 14.5,
        "CodingPro_State_Status": "White-Space State (0 Partners)",
        "Public_AI_Context": "Positioned as India's dedicated AI university near Mumbai; small cohort today but 100% brand alignment with on-device AI OS.",
        "scale_score": 4.5,
        "whitespace_score": 10.0,
        "credibility_hunger_score": 8.5,
        "economics_fit_score": 8.5,
        "placement_urgency_score": 8.5,
        "corridor_access_score": 9.0,
        "Recommended_Product": "Planto CoE + CodingPro Curriculum",
    },
    {
        "University": "Centurion University (CUTM)",
        "City": "Bhubaneswar / Paralakhemundi",
        "State": "Odisha",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A+",
        "NIRF_Rank_Band": "Skill University / Top 150 Band",
        "Approx_Students": 10500,
        "BTech_4Yr_Tuition_INR_L": 7.4,
        "CodingPro_State_Status": "Active State (JKU in Cuttack)",
        "Public_AI_Context": "10,500+ students focused on hands-on skill integration; strong fit for affordable virtual labs and AI placement readiness.",
        "scale_score": 8.0,
        "whitespace_score": 5.0,
        "credibility_hunger_score": 9.0,
        "economics_fit_score": 9.0,
        "placement_urgency_score": 9.0,
        "corridor_access_score": 7.5,
        "Recommended_Product": "CodingPro Virtual Labs + Placement Prep",
    },
    {
        "University": "Bennett University",
        "City": "Greater Noida",
        "State": "Uttar Pradesh",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A+",
        "NIRF_Rank_Band": "Unranked in NIRF Top 150",
        "Approx_Students": 11500,
        "BTech_4Yr_Tuition_INR_L": 16.0,
        "CodingPro_State_Status": "Active State (Sanskriti in Mathura)",
        "Public_AI_Context": "Times Group university with 11,500+ students; already holds NVIDIA/AWS labs so secondary pitch is on-device Vani/Medhara edge CoE.",
        "scale_score": 8.0,
        "whitespace_score": 5.0,
        "credibility_hunger_score": 7.5,
        "economics_fit_score": 8.5,
        "placement_urgency_score": 7.5,
        "corridor_access_score": 9.5,
        "Recommended_Product": "Planto x HP On-Device CoE",
    },
    {
        "University": "KIIT (Kalinga Institute of Industrial Tech)",
        "City": "Bhubaneswar",
        "State": "Odisha",
        "UGC_Status": "Deemed-to-be",
        "NAAC_Grade": "A++",
        "NIRF_Rank_Band": "Univ #17 / Overall #27 (2025)",
        "Approx_Students": 25000,
        "BTech_4Yr_Tuition_INR_L": 16.5,
        "CodingPro_State_Status": "Active State (JKU in Cuttack)",
        "Public_AI_Context": "25,000+ student Eastern India powerhouse; top-30 NIRF brand fits Planto enterprise-grade Z-Workstation CoE rather than turnkey B.Tech.",
        "scale_score": 9.5,
        "whitespace_score": 5.0,
        "credibility_hunger_score": 6.0,
        "economics_fit_score": 8.0,
        "placement_urgency_score": 7.0,
        "corridor_access_score": 8.0,
        "Recommended_Product": "Planto Z-Workstation CoE",
    },
    {
        "University": "PDEU (Pandit Deendayal Energy Univ.)",
        "City": "Gandhinagar",
        "State": "Gujarat",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A++",
        "NIRF_Rank_Band": "Engg #98 (2025)",
        "Approx_Students": 8000,
        "BTech_4Yr_Tuition_INR_L": 12.0,
        "CodingPro_State_Status": "Active State (JG, Vidhyadeep, BMU)",
        "Public_AI_Context": "Strong Gujarat engineering brand (1,260 annual B.Tech intake), but CodingPro already partners with 3 Gujarat universities.",
        "scale_score": 7.5,
        "whitespace_score": 4.0,
        "credibility_hunger_score": 7.5,
        "economics_fit_score": 9.5,
        "placement_urgency_score": 7.5,
        "corridor_access_score": 8.5,
        "Recommended_Product": "Planto x HP CoE",
    },
    {
        "University": "Manipal University Jaipur (MUJ)",
        "City": "Jaipur",
        "State": "Rajasthan",
        "UGC_Status": "State Private",
        "NAAC_Grade": "A+",
        "NIRF_Rank_Band": "Engg Top 100 Band",
        "Approx_Students": 10000,
        "BTech_4Yr_Tuition_INR_L": 16.5,
        "CodingPro_State_Status": "Active State (JNU Jaipur, Madhav)",
        "Public_AI_Context": "10,000+ residential campus in Jaipur; strong brand, though CodingPro already partners with Jaipur National University in the same city.",
        "scale_score": 8.0,
        "whitespace_score": 4.0,
        "credibility_hunger_score": 7.5,
        "economics_fit_score": 8.0,
        "placement_urgency_score": 7.5,
        "corridor_access_score": 8.0,
        "Recommended_Product": "Planto x HP CoE",
    },
]


def build_dataframe() -> pd.DataFrame:
    df = pd.DataFrame(UNIVERSITIES)
    df["Total_Score_100"] = sum(df[col] * w * 10.0 for col, w in WEIGHTS.items()).round(2)
    df = df.sort_values("Total_Score_100", ascending=False).reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    return df


def save_chart(df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    top12 = df.head(12).iloc[::-1]
    colors = ["#0F766E" if r <= 5 else "#475569" for r in top12["Rank"]]

    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=180)
    bars = ax.barh(top12["University"] + " (" + top12["State"] + ")", top12["Total_Score_100"], color=colors)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Weighted AI-Enabled Campus Fit Score (out of 100)", fontsize=10, fontweight="bold")
    ax.set_title("Top 12 Private Universities in India for CodingPro & Planto CoE", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, top12["Total_Score_100"]):
        ax.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}", va="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "top_universities_fit_score.png")
    plt.close(fig)


def export_excel(df: pd.DataFrame) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "universities_25_scored.csv", index=False)

    rubric_rows = [
        {"Feature": "Student Scale & Intake (scale_score)", "Weight": "20%", "What It Measures & Why It Matters": "Total campus students & B.Tech/BCA cohort size. Larger campuses amplify CodingPro seat revenue & make ₹0/query on-device labs far cheaper than cloud APIs."},
        {"Feature": "State White-Space (whitespace_score)", "Weight": "20%", "What It Measures & Why It Matters": "10/10 for states where CodingPro has 0 existing partners (KA, MH, WB, PB, UK, AP, TN, TS, CG, AS); 4-5/10 where CodingPro already has 1-3 partners (UP, GJ, RJ, OD)."},
        {"Feature": "Credibility vs. Hunger Sweet Spot", "Weight": "20%", "What It Measures & Why It Matters": "NAAC A/A+ & mid-NIRF universities have strong UGC credibility AND urgent motivation to adopt turnkey AI Campus + CoE branding, unlike already-saturated NIRF Top-20 giants."},
        {"Feature": "Tuition & Economics Fit", "Weight": "15%", "What It Measures & Why It Matters": "4-year B.Tech tuition in ₹8L-₹16L gives institutions margin to bundle CodingPro labs / Planto CoE without pricing out regional students."},
        {"Feature": "AI & Placement Modernization Urgency", "Weight": "15%", "What It Measures & Why It Matters": "How strongly automated AI evaluation, virtual labs, and AI mock interviews solve placement conversion bottlenecks."},
        {"Feature": "Regional Tech Corridor Access", "Weight": "10%", "What It Measures & Why It Matters": "Proximity to IT hiring hubs (Bengaluru, Pune, NCR, Hyderabad, Chandigarh, Kolkata, Bhubaneswar) for internships and corporate drives."},
    ]

    top5_rows = df.head(5)[[
        "Rank", "University", "City", "State", "NAAC_Grade", "NIRF_Rank_Band",
        "Approx_Students", "BTech_4Yr_Tuition_INR_L", "Total_Score_100",
        "Recommended_Product", "Public_AI_Context",
    ]]

    xlsx_path = OUT_DIR / "University_Scoring_Sheet.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="25_Universities_Scored", index=False)
        top5_rows.to_excel(writer, sheet_name="Top_5_Priority_Targets", index=False)
        pd.DataFrame(rubric_rows).to_excel(writer, sheet_name="Scoring_Rubric", index=False)

        header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)
        top5_fill = PatternFill(start_color="ECFDF5", end_color="ECFDF5", fill_type="solid")

        for sheet_name in writer.sheets:
            ws = writer.sheets[sheet_name]
            ws.freeze_panes = "A2"
            for col_idx in range(1, ws.max_column + 1):
                cell = ws.cell(row=1, column=col_idx)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

            for r_idx in range(2, ws.max_row + 1):
                for c_idx in range(1, ws.max_column + 1):
                    c = ws.cell(row=r_idx, column=c_idx)
                    c.alignment = Alignment(vertical="top", wrap_text=True)
                    if sheet_name == "25_Universities_Scored" and r_idx <= 6:
                        c.fill = top5_fill

            for col_idx in range(1, ws.max_column + 1):
                col_letter = get_column_letter(col_idx)
                max_len = max(
                    len(str(ws.cell(row=r, column=col_idx).value or ""))
                    for r in range(1, ws.max_row + 1)
                )
                ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 44)


def main() -> None:
    df = build_dataframe()
    export_excel(df)
    save_chart(df)
    print(df[["Rank", "University", "State", "NAAC_Grade", "Approx_Students", "Total_Score_100"]].to_string(index=False))


if __name__ == "__main__":
    main()
