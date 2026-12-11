from careergraph_jobs.text_clean import html_to_text, looks_like_html


def test_double_escaped_and_live_html_and_plain_text():
    assert html_to_text("&amp;lt;p&amp;gt;Twice&amp;lt;/p&amp;gt;") == "Twice"
    assert html_to_text("<p>R &amp; Python</p><br>SQL") == "R & Python\nSQL"
    # Comparison signs and C++ in ordinary text are not markup.
    assert not looks_like_html("Use <5 years? R &lt; Python, C++ & SQL")
    assert html_to_text("Plain\n\ntext") == "Plain\ntext"
