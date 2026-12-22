import html
s = html.escape('![test](url) $100')
print(repr(s))