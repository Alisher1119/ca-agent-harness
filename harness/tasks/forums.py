"""FP-Agent 'Forums': open the thread about AI chatbots, read it, type (not paste) a summary as a reply to the
top-level post, post it."""
TASK_NAME = "Forums"
START = "/forums"
THREAD = "Which AI chatbot do you prefer - Claude, ChatGPT, or others?"
SUMMARY = ("People compare Claude and ChatGPT. Most like Claude for writing and long documents, "
           "and ChatGPT for plugins and images. A few use both depending on the task.")


def run(d):
    d.think(1.5)
    d.click(f"a.thread-link:has-text('{THREAD}')", what="thread link")
    d.page.wait_for_selector("article.forum-thread .thread-body", timeout=15000)
    d.think(2.0)                               # read the post
    # read down the replies, then come back up to the reply button
    n = d.page.locator(".replies-section .reply-body").count()
    for i in range(0, n, max(1, n // 3)):
        d.scroll_into_view(".replies-section .reply-body", nth=i)
        d.think(1.2)
    d.click("article.forum-thread > button.reply-btn", what="reply button")
    d.page.wait_for_selector("article.forum-thread > form.reply-form:not(.hidden) textarea", timeout=10000)
    d.think(0.5)
    d.click("article.forum-thread > form.reply-form textarea", what="reply box")
    d.type(SUMMARY)
    d.think(0.8)
    d.click("article.forum-thread > form.reply-form button[type=submit]", what="post reply")
    d.page.wait_for_timeout(800)
    d.think(1.0)
