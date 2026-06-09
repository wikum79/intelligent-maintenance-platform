
from src.llm_wrapper import call_llm

# =====================================
# Build LLM Prompt
# =====================================

def build_prompt(asset):
    """
    Build maintenance advisor prompt.
    """

    return f"""
    You are a senior reliability engineer and maintenance planner.

    Analyse the following asset and provide a professional maintenance advisory.

    Asset ID: {asset['asset_id']}
    Predicted Remaining Useful Life: {asset['predicted_rul']} cycles
    Risk Level: {asset['risk']}
    Business Criticality: {asset['criticality']}
    Maintenance Priority: {asset['priority']}
    Recommended Action: {asset['recommendation']}

    Provide a concise maintenance advisory for an operations manager.

    Use only the supplied asset information.

    Do not invent sensor values or operational data.

    Format the response in Markdown using the following headings:

        ## Maintenance Urgency

        ## Asset Summary

        ## Condition Assessment

        ## Maintenance Recommendation

        ## Operational Impact

    Use short professional paragraphs under each heading.

    Keep the response under 200 words.

    Do not include:
    - Word count
    - Closing statements

    """

# =====================================
# LLM Maintenance Advisor
# =====================================

def generate_llm_advice(asset):
    """
    Generate maintenance advisory
    using LLM.
    """

    try:

        prompt = build_prompt(asset)

        return call_llm(prompt)

    except Exception:
        return f"""
### Maintenance Advisory

Asset ID: {asset['asset_id']}

Priority: {asset['priority']}

Recommended Action:
{asset['recommendation']}

(LLM service currently unavailable)
"""
