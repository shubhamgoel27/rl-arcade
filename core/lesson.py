"""Shared lesson rendering for RL Arcade pages."""
import streamlit as st
from core.renderer import get_concept_visual


def render_theory(concept):
    """Render theory sections progressively with visuals and TL;DR summaries.

    Expects concept["theory_sections"] to be a list of dicts with:
    - title: section header
    - tldr: 1-2 sentence plain English summary
    - content: detailed explanation with math (markdown)
    - visual: optional key into CONCEPT_VISUALS registry
    - visual_caption: optional caption for the visual
    """
    sections = concept.get("theory_sections")
    if not sections:
        # Fallback to old single-string theory
        with st.expander("Theory Deep Dive", expanded=True):
            st.markdown(concept.get("theory", ""))
        return

    st.header("Theory Deep Dive")

    for i, section in enumerate(sections):
        st.subheader(section["title"])

        # TL;DR always visible
        st.markdown(f"> **TL;DR:** {section['tldr']}")

        # Visual before or after the math (if present)
        if "visual" in section:
            try:
                fig = get_concept_visual(section["visual"])
                st.plotly_chart(fig, use_container_width=True)
                if "visual_caption" in section:
                    st.caption(section["visual_caption"])
            except Exception:
                pass  # Visual not available, skip gracefully

        # Detailed content in expandable section
        with st.expander("Read the details", expanded=(i < 2)):
            st.markdown(section["content"])

        # Light separator between sections
        if i < len(sections) - 1:
            st.markdown("---")
