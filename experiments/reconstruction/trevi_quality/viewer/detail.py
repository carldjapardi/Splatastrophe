from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import itertools

root = Path('out')
small = root / 'catalog-320'
keys = ('distant-size2-fill0', 'distant-size2-fill1', 'distant-size0.7-fill0', 'distant-size0.7-fill1')
titles = ('2 px · gap fill off', '2 px · gap fill on', '0.7 px · gap fill off', '0.7 px · gap fill on')
sheet = Image.new('RGB', (960, 858), '#17202a')
draw = ImageDraw.Draw(sheet)
font = ImageFont.load_default(size=20)
for i, (key, title) in enumerate(zip(keys, titles)):
    left, top = (i % 2) * 480, (i // 2) * 429
    with Image.open(small / f'{key}.png') as frame:
        crop = frame.crop((80, 55, 240, 185)).resize((480, 390), Image.Resampling.NEAREST)
        sheet.paste(crop, (left, top + 39))
    draw.text((left + 12, top + 10), title, font=font, fill='#fff')
sheet.save(root / 'catalog-320-distant-detail.png')

views = ('front', 'side', 'rear', 'close', 'distant')
count = 0
for resolution, view, fill, bg in itertools.product((800, 320), views, (0, 1), ('', '-black', '-white')):
    folder = root / f'catalog-{resolution}'
    paths = [folder / f'{view}-size{size}-fill{fill}{bg}.png' for size in (0.7, 0)]
    assert paths[0].read_bytes() == paths[1].read_bytes(), paths
    count += 1
print(f'Verified {count} identical 0.7/0 browser capture pairs')
