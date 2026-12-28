from app.citations import IDK, CitationStreamer, clean_answer


def stream(text, n, size=3):
    s = CitationStreamer(n)
    out = "".join(s.feed(text[i:i + size]) for i in range(0, len(text), size))
    return out + s.finish()


def test_clean_keeps_only_retrieved_ids():
    text, used = clean_answer("Revenue was $4.2M [1]. See also [7].", 3)
    assert text == "Revenue was $4.2M [1]. See also." and used == [1]


def test_clean_uncited_answer_becomes_idk():
    assert clean_answer("Revenue was $4.2M.", 3) == (IDK, [])
    assert clean_answer("I don't know [1].", 3) == (IDK, [])


def test_streamer_matches_clean_answer():
    for text in ["Revenue was $4.2M [1]. Staff: 48 [2][9].", "No citation here.", "I don't know.",
                 "Arrays like a[i] are fine [1].", "Starts [3] with cite"]:
        expected, _ = clean_answer(text, 3)
        got = stream(text, 3)
        assert got.strip() == expected, (text, got)


def test_streamer_holds_text_until_first_citation():
    s = CitationStreamer(2)
    assert s.feed("Revenue was 4.2M ") == ""
    assert s.feed("[1] and") == "Revenue was 4.2M [1] and"
