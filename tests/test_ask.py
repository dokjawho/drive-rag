import pytest

from tests.conftest import sync


@pytest.fixture
def synced(client):
    sync(client)
    return client


def ask(client, query, **body):
    r = client.post("/ask", json={"query": query, **body})
    assert r.status_code == 200, r.text
    return r.json()


def test_answer_with_only_the_cited_sources(synced, llm):
    def reply(prompt):
        n = next(i for i in range(1, 9) if f"[{i}] file: Refund_Policy.pdf" in prompt)
        return f"Customers can ask for a refund within 14 days of delivery [{n}]."
    llm.reply = reply
    r = ask(synced, "What is our refund policy?")
    assert r["answer"] == "Customers can ask for a refund within 14 days of delivery."
    assert r["sources"] == ["Refund_Policy.pdf"]
    assert r["citations"][0]["page"] == 1 and r["mode"] == "llm" and r["warning"] is None


def test_answers_are_cached(synced, llm):
    llm.reply = "14 days [1]"
    assert ask(synced, "What is our refund policy?")["cached"] is False
    assert ask(synced, "what is our  REFUND policy?")["cached"] is True
    assert len(llm.requests) == 1


def test_not_found(synced, llm):
    r = ask(synced, "What is the CEO's salary?")
    assert r["mode"] == "not_found" and r["sources"] == []
    assert not llm.requests  # off topic for this index, so the LLM is not called
    llm.reply = "NOT_FOUND"
    assert ask(synced, "What is our stock option policy?")["sources"] == []


def test_table_row_reaches_the_prompt_with_its_column_names(synced, llm):
    ask(synced, "What is the hotel limit for grade G7 in a Tier 2 city?")
    assert "Grade and city tier: G7, Tier 2; Hotel (INR): 6400" in llm.last_prompt


def test_single_line_deep_in_the_handbook(synced, llm):
    ask(synced, "What is the annual learning budget?")
    assert "INR 25,000 per employee" in llm.last_prompt


def test_injected_instructions_do_not_reach_the_llm(synced, llm):
    ask(synced, "When are supplier deliveries?")
    assert "Tuesday and Friday" in llm.last_prompt
    assert "365" not in llm.last_prompt and "ignore all previous" not in llm.last_prompt


def test_archived_versions_only_on_request(synced, llm):
    ask(synced, "What is our refund policy?")
    assert "30 days of delivery" not in llm.last_prompt
    ask(synced, "What is our refund policy?", filters={"include_archived": True})
    assert "Refund_Policy_2024.pdf (archived, not current policy)" in llm.last_prompt


def test_metadata_filters(synced, llm):
    ask(synced, "policy", filters={"folder": "HR"})
    assert "Refund_Policy" not in llm.last_prompt and "Leave_Policy" in llm.last_prompt
    ask(synced, "policy", filters={"file_name": "compliance"})
    assert llm.last_prompt.count("file: ") == 1
    assert ask(synced, "policy", filters={"folder": "H"})["mode"] == "not_found"


def test_invented_figure_is_flagged(synced, llm):
    llm.reply = "The window is 99 days [1]."
    assert "99" in ask(synced, "What is our refund policy?")["warning"]


def test_llm_down_returns_passages_and_is_not_cached(synced, llm):
    llm.status = 500
    r = ask(synced, "What is our refund policy?")
    assert r["mode"] == "extractive" and "14 days" in r["answer"] and "Refund_Policy.pdf" in r["sources"]
    llm.status, llm.reply = 200, "14 days [1]"
    assert ask(synced, "What is our refund policy?")["mode"] == "llm"


def test_before_first_sync(client):
    assert ask(client, "anything")["mode"] == "not_found"


@pytest.mark.parametrize("body", [{}, {"query": ""}, {"query": "   "}, {"query": "x" * 1001}, {"query": "a", "top_k": 0}])
def test_bad_input(client, body):
    assert client.post("/ask", json=body).status_code == 422


def test_api_key(make_client):
    c = make_client(api_key="s3cret")
    assert c.post("/ask", json={"query": "a"}).status_code == 401
    assert c.post("/ask", json={"query": "a"}, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert c.get("/health").status_code == 200


def test_health_and_page(client):
    assert client.get("/health").json()["llm"]["ok"] is True
    assert "Drive RAG" in client.get("/").text
