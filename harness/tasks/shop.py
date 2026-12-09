"""FP-Agent 'Shopping': search for keyboards, set the price filter to under $50, add the first three results to
the cart, open the cart."""
TASK_NAME = "Shopping"
START = "/shop"


def run(d):
    d.think(1.5)                               # look at the page
    d.click("#search-input", what="search box")
    d.think(0.3)
    d.type("keyboards")
    d.think(0.3)
    d.press("Enter")
    d.page.wait_for_selector("#products-grid .add-to-cart", timeout=15000)
    d.think(1.5)                               # read the results
    d.choose("#price-select", "0-50")
    d.page.wait_for_timeout(300)
    d.think()
    for i in range(3):
        d.click("#products-grid .add-to-cart", nth=i, what=f"add to cart #{i + 1}")
        d.think(0.7)
    d.click("#cart-button", what="cart")
    d.page.wait_for_selector("#cart-page.active, #cart-items .cart-item", timeout=15000)
    d.think(1.0)                               # look at the cost breakdown
