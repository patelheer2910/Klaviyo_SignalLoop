"""Signal Loop - Streamlit UI.

Single page, three regions:
  Sidebar         : corpus stats + held-out eval trigger + chart
  Main (top)      : goal input + generate button
  Main (output)   : campaign card + per-component rating widgets
                    + 'what the system learned' transparency expander
"""

from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from core import eval as eval_mod
from core import generator, retriever, store

st.set_page_config(page_title="Signal Loop", page_icon=None, layout="wide")

# ---------------------------------------------------------------------------
# Bootstrap: ensure DB exists & is seeded once per process
# ---------------------------------------------------------------------------
store.init_db()
if "seeded_check" not in st.session_state:
    if store.stats()["total_generations"] == 0:
        from scripts.seed_db import seed  # local import to keep startup light
        seed()
        retriever.invalidate_cache()
    st.session_state["seeded_check"] = True

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Signal Loop")
st.markdown(
    "**Campaign tools should learn your brand voice from feedback, "
    "not from fine-tuning.** Every rating reshapes the next generation. "
    "No retraining. No model swap. Just a memory that gets opinionated."
)
st.divider()

# ---------------------------------------------------------------------------
# Sidebar: corpus stats + eval
# ---------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Corpus")
    s = store.stats()
    c1, c2 = st.columns(2)
    c1.metric("Generations", s["total_generations"])
    c2.metric("Ratings", s["total_ratings"])
    if s["per_component"]:
        per_comp_df = pd.DataFrame([
            {"component": k, "avg": v["avg"], "n": v["n"]}
            for k, v in s["per_component"].items()
        ])
        st.dataframe(per_comp_df, hide_index=True, use_container_width=True)

    st.divider()
    st.subheader("Held-out eval")
    st.caption("10 goals never shown to you. LLM-as-judge scores before/after the loop.")
    if st.button("Run eval", use_container_width=True):
        with st.spinner("Scoring before/after on 10 held-out goals..."):
            result = eval_mod.run_eval()
        st.session_state["last_eval"] = result

    if "last_eval" in st.session_state:
        summary = st.session_state["last_eval"]["summary"]
        chart_df = pd.DataFrame([
            {"dimension": k, "score": summary["before"][k], "variant": "before loop"}
            for k in ("specificity", "brand_fit", "actionability")
        ] + [
            {"dimension": k, "score": summary["after"][k], "variant": "after loop"}
            for k in ("specificity", "brand_fit", "actionability")
        ])
        chart = (
            alt.Chart(chart_df)
            .mark_bar()
            .encode(
                x=alt.X("dimension:N", title=None),
                y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 5])),
                color=alt.Color("variant:N", legend=alt.Legend(title=None, orient="bottom")),
                xOffset="variant:N",
            )
            .properties(height=220)
        )
        st.altair_chart(chart, use_container_width=True)
        st.caption(
            f"Delta: specificity {summary['delta']['specificity']:+.2f}, "
            f"brand_fit {summary['delta']['brand_fit']:+.2f}, "
            f"actionability {summary['delta']['actionability']:+.2f}"
        )

# ---------------------------------------------------------------------------
# Main: goal input
# ---------------------------------------------------------------------------
goal = st.text_area(
    "What's the campaign goal?",
    placeholder="e.g. Win back customers who haven't ordered in 60 days",
    height=80,
    key="goal_input",
)

c1, c2 = st.columns([1, 4])
with c1:
    do_generate = st.button("Generate", type="primary", use_container_width=True)
with c2:
    run_critique = st.checkbox("Run critique pass (uses negative-signal rules)", value=True)

# Trigger generation
if do_generate and goal.strip():
    with st.spinner("Retrieving examples + generating + critiquing..."):
        result = generator.generate(goal.strip(), run_critique=run_critique)
    st.session_state["last_result"] = result
    retriever.invalidate_cache()  # new generation could affect future retrievals once rated

# ---------------------------------------------------------------------------
# Main: render last result
# ---------------------------------------------------------------------------
result = st.session_state.get("last_result")
if result:
    out = result["output"]
    st.subheader(out.get("segment_name", "Generated campaign"))
    st.code(out.get("segment_definition", ""), language="text")

    st.markdown("**Subject lines (A / B / C)**")
    for i, s_line in enumerate(out.get("subject_lines", []), 1):
        st.markdown(f"{i}. {s_line}")

    st.markdown(f"**Preview text:** {out.get('preview_text', '')}")
    st.markdown("**Email body**")
    st.markdown(f"> {out.get('email_body', '')}")
    st.markdown(f"**Send time:** {out.get('send_time_recommendation', '')}")

    # Transparency: what did the loop actually do?
    with st.expander("What the system learned from your past ratings"):
        ex = result["examples_used"]
        st.markdown(f"**Positive examples retrieved:** {len(ex['positive'])}")
        for e in ex["positive"]:
            st.markdown(
                f"- gen #{e['gen_id']} - rating {e['avg_rating']:.1f} - "
                f"similarity {e['similarity']:.2f} - _{e['goal']}_"
            )
        st.markdown(f"**Negative examples retrieved:** {len(ex['negative'])}")
        for e in ex["negative"]:
            st.markdown(
                f"- gen #{e['gen_id']} - rating {e['avg_rating']:.1f} - "
                f"similarity {e['similarity']:.2f} - _{e['goal']}_"
            )
        if result["critique_ran"]:
            st.markdown("**Critique notes**")
            for n in result["critique_notes"]:
                st.markdown(f"- {n}")
        else:
            st.caption("Critique pass skipped (no negative examples in pool yet).")

    # Rating widgets
    st.divider()
    st.markdown("**Rate this generation** - every star reshapes the next one.")
    rcols = st.columns(4)
    components = [("segment", rcols[0]), ("subjects", rcols[1]),
                  ("body", rcols[2]), ("overall", rcols[3])]
    for comp, col in components:
        with col:
            val = st.slider(
                comp.capitalize(), 1, 5, 3, key=f"rate_{result['gen_id']}_{comp}"
            )
            if st.button(f"Submit {comp}", key=f"btn_{result['gen_id']}_{comp}"):
                store.insert_rating(result["gen_id"], comp, val)
                retriever.invalidate_cache()
                st.success(f"Recorded {comp}: {val}")

else:
    st.info(
        "Enter a goal and hit Generate. The first run draws on 14 pre-rated "
        "seed campaigns; every rating you add steers future generations."
    )
