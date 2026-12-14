"""Granite-specific final-answer protocol shared by live requests and prefix layouts."""

FINAL_FORMAT = (
    "Submit your final answer as an assistant text message containing exactly one fenced SQL block. "
    "Use execute_sql only to test an intermediate query. Never call execute_sql to submit your final SQL. "
    "If a tested query answers the question, copy the complete SQL into your text reply and end the reply. "
    "On the final turn, tools are unavailable. Even if you have not tested a query, return your best SQL "
    "in the text block. Do not output a tool call, function markup, JSON, or prose around the block. "
    "The opening line is three backticks immediately followed by sql. The closing line is three backticks. "
    "Example of the required format for a question asking for the number of orders:\n"
    "```sql\nSELECT COUNT(*) FROM orders;\n```"
)


def system_prompt(original):
    return FINAL_FORMAT + "\n\n" + original


LAST_TURN = (
    "Final answer now. Write the SQL itself in your assistant text reply. "
    "Do not call execute_sql or any other tool. Start the reply with ```sql on its own line, "
    "write the complete query for this user's question, close with ``` on its own line, and stop."
)
