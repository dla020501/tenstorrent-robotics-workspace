from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b=p.chromium.launch(args=['--no-sandbox'])
    page=b.new_page(viewport={'width':390,'height':844})
    page.goto('http://127.0.0.1:8763/models/mapush.html')
    print(page.evaluate("""()=>[innerWidth,document.documentElement.scrollWidth,[...document.querySelectorAll('body *')].filter(n=>n.getBoundingClientRect().right>innerWidth+2&&!n.closest('.tablewrap')).slice(0,28).map(n=>[n.tagName,n.className,n.id,Math.round(n.getBoundingClientRect().right),n.textContent.slice(0,62)])]"""))
