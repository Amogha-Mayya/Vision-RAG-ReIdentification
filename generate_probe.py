from PIL import Image
img = Image.open("data/probe/0004_c1s6_016996_00.jpg")
w, h = img.size
img.crop((0, int(h * 0.45), w, h)).save("data/probe/occluded_lower_example.jpg")