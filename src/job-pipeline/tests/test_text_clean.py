from careergraph_jobs.source_enrichment import plain, source_text
from careergraph_jobs.text_clean import html_to_text, looks_like_html


def test_greenhouse_escaped_html_loses_its_tags():
    content = ("&lt;p&gt;&lt;strong&gt;Location-based hybrid policy:&lt;/strong&gt; at least 25% in office.&lt;/p&gt;"
               "&lt;ul&gt;&lt;li&gt;2+ &lt;span class=&quot;todo&quot;&gt;years&lt;/span&gt; of experience&lt;/li&gt;&lt;/ul&gt;")
    text, fields = source_text("greenhouse", {"content": content})
    assert text == "Location-based hybrid policy: at least 25% in office.\n2+ years of experience"
    assert fields == ["content"] and not looks_like_html(text)


def test_double_escaped_and_live_html_and_plain_text():
    assert html_to_text("&amp;lt;p&amp;gt;Twice&amp;lt;/p&amp;gt;") == "Twice"
    assert plain("<p>R &amp; Python</p><br>SQL") == "R & Python\nSQL"
    # Comparison signs and C++ in ordinary text are not markup.
    assert not looks_like_html("Use <5 years? R &lt; Python, C++ & SQL")
    assert html_to_text("Plain\n\ntext") == "Plain\ntext"
