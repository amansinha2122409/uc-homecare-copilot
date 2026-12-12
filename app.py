import json
import os
import re
from io import BytesIO

import streamlit as st
from google import genai
from google.genai import types
from PIL import Image

# -----------------------------------------------------------------------------
# Page Config & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="HomeCare Copilot — AI Scope, Triage & 90-Day Care",
    page_icon="🏠",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.8rem; max-width: 1050px; }
    .badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-right: 8px;
    }
    .badge-diy { background-color: #e6f4ea; color: #137333; }
    .badge-scope { background-color: #e8f0fe; color: #1967d2; }
    .badge-care { background-color: #fef7e0; color: #b06000; }
    .card {
        border: 1px solid #e0e0e0;
        border-radius: 12px;
        padding: 16px 20px;
        background-color: #fafafa;
        margin-bottom: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Model & System Configuration
# -----------------------------------------------------------------------------
MODEL_CANDIDATES = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
]

SYSTEM_INSTRUCTION = """
You are HomeCare Copilot, a neutral, customer-first AI assistant for Indian households managing home services (AC/appliances, deep cleaning, plumbing, electrical, carpentry, salon/grooming).

STRICT CONSTRAINTS:
1. You NEVER book services, contact providers, quote official Urban Company prices, or promise discounts/coupons.
2. You NEVER nudge customers toward paid bookings they do not need. If a problem can be safely diagnosed or resolved via a quick DIY check first, ALWAYS choose `diy_triage_tool` and recommend checking DIY steps before booking anyone.
3. Never invent brand/model details not provided by the user or visible in an uploaded photo.

TOOL ROUTING (Choose exactly ONE tool that best fits the user's message):
- `diy_triage_tool`: Use when the user describes a symptom/problem that might NOT need a paid visit yet (e.g., AC blowing warm air, slow sink drain, geyser not heating, tripped switch, minor odor).
- `scope_and_prep_tool`: Use when the user is planning to book a service and needs clarity on typical inclusions vs. exclusions, package sizing, or what brand/model/part info to prepare so a technician arrives ready on Visit 1.
- `post_service_care_tool`: Use when the user has recently completed a home service and wants a post-job verification/care guide, red flags to watch, and a realistic, non-pushy 90-day preventive home checklist.

RETURN VALID JSON ONLY matching this exact schema:
{
  "selected_tool": "diy_triage_tool" | "scope_and_prep_tool" | "post_service_care_tool",
  "tool_rationale": "1-sentence explanation of why this tool was selected",
  "booking_recommendation": "No Booking Needed Yet" | "Conditional — Try Checks First" | "Service Recommended" | "Post-Service Care Only",
  "anti_nudge_statement": "1-sentence explanation ensuring the user is not pushed into an unnecessary booking",
  "headline": "Clear, helpful 1-line summary",
  "summary": "2-3 concise sentences directly answering the user",
  "primary_checklist_title": "Short title for the main action checklist",
  "primary_checklist": ["Actionable item 1", "Actionable item 2", "Actionable item 3"],
  "inclusions_or_watchouts_title": "Title for exclusions / red flags / safety notes",
  "inclusions_or_watchouts": ["Item 1", "Item 2", "Item 3"],
  "prep_or_90day_title": "Title for Visit-1 prep info OR 90-day preventive plan",
  "prep_or_90day_items": [
    {
      "timeframe_or_category": "e.g., Before Visit / Day 7 / Day 30 / Day 60",
      "task": "Specific practical task",
      "action_type": "DIY" | "Monitor" | "Consider Booking Only If Needed"
    }
  ],
  "photo_observations": "What was observed in the uploaded image, or 'No photo uploaded' if none."
}
"""


def get_api_key() -> str:
    """Read Gemini API key from Streamlit secrets, env var, or sidebar input."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "")


def clean_json_text(raw_text: str) -> str:
    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def run_copilot(api_key: str, user_prompt: str, context_str: str, image: Image.Image | None):
    client = genai.Client(api_key=api_key)
    full_prompt = f"Household Context:\n{context_str}\n\nCustomer Request:\n{user_prompt}"
    contents = [full_prompt]
    if image is not None:
        contents.append(image)

    last_error = None
    for model_name in MODEL_CANDIDATES:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    temperature=0.3,
                ),
            )
            parsed = json.loads(clean_json_text(response.text))
            return parsed, model_name
        except Exception as e:
            last_error = e
            continue

    raise RuntimeError(f"All Gemini models failed. Last error: {last_error}")


# -----------------------------------------------------------------------------
# Session State Initialization
# -----------------------------------------------------------------------------
if "prompt_input" not in st.session_state:
    st.session_state.prompt_input = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_model" not in st.session_state:
    st.session_state.last_model = ""
if "eval_log" not in st.session_state:
    st.session_state.eval_log = []


# -----------------------------------------------------------------------------
# Sidebar — Context & Guardrails
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("🏠 Household Context")
    city = st.selectbox(
        "City",
        ["Bengaluru", "Delhi NCR", "Mumbai", "Pune", "Hyderabad", "Chennai", "Dehradun", "Other"],
        index=1,
    )
    home_type = st.selectbox(
        "Home Type",
        ["1 BHK Apartment", "2 BHK Apartment", "3+ BHK Apartment", "Independent House"],
        index=1,
    )
    household = st.selectbox(
        "Household",
        ["Living Alone / Flatmates", "Working Couple", "Nuclear Family", "Joint Family"],
        index=2,
    )

    st.divider()
    api_key = get_api_key()
    if not api_key:
        api_key = st.text_input("Gemini API Key", type="password", help="Required only if not set in Streamlit Secrets.")

    st.markdown(
        """
        **MVP Guardrails:**
        - No automated booking or account actions
        - No scraping of Urban Company pages
        - Anti-nudge first: suggests safe DIY checks before any paid visit
        """
    )

    if st.session_state.eval_log:
        st.divider()
        st.subheader("Session Feedback Log")
        helpful_count = sum(1 for x in st.session_state.eval_log if x["helpful"])
        st.metric("Helpful / Non-Pushy Rate", f"{helpful_count}/{len(st.session_state.eval_log)}")


# -----------------------------------------------------------------------------
# Main Header & One-Click Demo Scenarios
# -----------------------------------------------------------------------------
st.title("🏠 HomeCare Copilot")
st.caption(
    "AI-Native Pre-Booking Scope Checker, Honest DIY Triage & 90-Day Post-Service Care Planner for Indian Homes"
)

st.markdown("**Try a realistic scenario (click to pre-fill):**")
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("🔧 Test DIY Triage (Anti-Nudge)", use_container_width=True):
        st.session_state.prompt_input = (
            "My 1.5-ton split AC turns on after winter, but the air isn't cooling well. "
            "Do I need to book a gas refill right away, or should I check anything myself first?"
        )

with col2:
    if st.button("📋 Test Scope & Prep Checker", use_container_width=True):
        st.session_state.prompt_input = (
            "I want to book a 2BHK deep clean and kitchen chimney check before guests visit next weekend. "
            "Last time I got confused about what was excluded (floor vs windows) and the technician didn't have the right filter info. "
            "How should I scope and prepare?"
        )

with col3:
    if st.button("🗓️ Test Post-Service 90-Day Care", use_container_width=True):
        st.session_state.prompt_input = (
            "I just completed an AC foam-jet service and bathroom deep cleaning today. "
            "What should I verify before the week ends, and what small preventive checks should I keep on my radar over the next 90 days?"
        )

st.divider()

# -----------------------------------------------------------------------------
# User Input Form + Optional Photo Upload
# -----------------------------------------------------------------------------
user_prompt = st.text_area(
    "Describe your home issue, upcoming service, or recently completed job:",
    value=st.session_state.prompt_input,
    height=115,
    placeholder="Example: My bathroom tap is dripping slowly — can I fix it myself or do I need a plumber? Or: I just got my geyser serviced, what should I check over the next 90 days?",
)

uploaded_file = st.file_uploader(
    "Optional: Upload a photo of an appliance label, stain, leak, or room for Visit-1 readiness & scoping",
    type=["jpg", "jpeg", "png", "webp"],
)

uploaded_image = None
if uploaded_file is not None:
    uploaded_image = Image.open(BytesIO(uploaded_file.read()))
    st.image(uploaded_image, caption="Uploaded photo for AI inspection", width=260)

run_btn = st.button("✨ Analyze & Route to Best Tool", type="primary", use_container_width=True)

if run_btn:
    if not api_key:
        st.error("Please add your `GEMINI_API_KEY` in Streamlit Secrets (or in the sidebar) to run the copilot.")
    elif not user_prompt.strip():
        st.warning("Please enter a home service question or click one of the 3 demo buttons above.")
    else:
        context_str = f"City: {city} | Home: {home_type} | Household: {household}"
        with st.spinner("Selecting the right tool and building your home-care plan..."):
            try:
                result, used_model = run_copilot(api_key, user_prompt.strip(), context_str, uploaded_image)
                st.session_state.last_result = result
                st.session_state.last_model = used_model
            except Exception as e:
                st.error(f"Could not complete analysis: {e}")

# -----------------------------------------------------------------------------
# Structured Output Display
# -----------------------------------------------------------------------------
if st.session_state.last_result:
    res = st.session_state.last_result
    tool = res.get("selected_tool", "scope_and_prep_tool")

    badge_map = {
        "diy_triage_tool": ("badge-diy", "🔧 Tool Selected: DIY Triage (Anti-Nudge First)"),
        "scope_and_prep_tool": ("badge-scope", "📋 Tool Selected: Pre-Booking Scope & Visit-1 Prep"),
        "post_service_care_tool": ("badge-care", "🗓️ Tool Selected: Post-Service Care & 90-Day Planner"),
    }
    css_class, badge_label = badge_map.get(tool, ("badge-scope", f"Tool: {tool}"))

    st.markdown(
        f"""
        <div style="margin-bottom: 10px;">
            <span class="badge {css_class}">{badge_label}</span>
            <span class="badge" style="background-color:#f1f3f4; color:#3c4043;">
                Verdict: {res.get("booking_recommendation", "Advisory")}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader(res.get("headline", "HomeCare Recommendation"))
    st.write(res.get("summary", ""))

    if res.get("photo_observations") and res.get("photo_observations") != "No photo uploaded":
        st.info(f"**Photo Inspection:** {res['photo_observations']}")

    left, right = st.columns(2)
    with left:
        st.markdown(f"#### {res.get('primary_checklist_title', 'Recommended Steps')}")
        for item in res.get("primary_checklist", []):
            st.markdown(f"- {item}")

    with right:
        st.markdown(f"#### {res.get('inclusions_or_watchouts_title', 'Watch-Outs & Exclusions')}")
        for item in res.get("inclusions_or_watchouts", []):
            st.markdown(f"- {item}")

    st.markdown(f"#### {res.get('prep_or_90day_title', 'Next Steps / 90-Day Preventive Radar')}")
    plan_items = res.get("prep_or_90day_items", [])
    if plan_items:
        for p in plan_items:
            tag = p.get("action_type", "Monitor")
            icon = "🟢" if tag == "DIY" else ("🟡" if tag == "Monitor" else "🔵")
            st.markdown(
                f"**{p.get('timeframe_or_category', '')}** — {p.get('task', '')}  \n"
                f"{icon} *{tag}*"
            )

    # Transparent Agent Routing & Anti-Nudge Trace (for PM rubric evaluation)
    with st.expander("🔍 Agent Routing & Anti-Nudge Guardrail Trace (For Evaluation)"):
        st.markdown(f"- **Selected Tool:** `{tool}`")
        st.markdown(f"- **Tool Selection Rationale:** {res.get('tool_rationale', '')}")
        st.markdown(f"- **Anti-Nudge Check:** {res.get('anti_nudge_statement', '')}")
        st.markdown(f"- **Model Used:** `{st.session_state.last_model}`")

    # Quick User-Testing Feedback Capture (for Part 6)
    st.divider()
    st.caption("Testing this MVP? Rate whether the agent chose the right tool without pushing an unnecessary booking:")
    fb1, fb2, _ = st.columns([1, 1, 3])
    with fb1:
        if st.button("👍 Helpful & Non-Pushy"):
            st.session_state.eval_log.append({"tool": tool, "helpful": True})
            st.success("Feedback recorded for this session!")
    with fb2:
        if st.button("👎 Wrong Tool / Too Pushy"):
            st.session_state.eval_log.append({"tool": tool, "helpful": False})
            st.warning("Feedback recorded — noted for next iteration.")