from PIL import Image
import random
import yaml

def palette_to_image(palette: list, width: int=256, height: int=256):

    # 新規イメージ作成（RGBモード）
    img = Image.new("RGB", (width, height))

    # ピクセルを操作するためにロード
    pixels = img.load()

    # まず、全ピクセルをランダムなパレット色で埋める
    for y in range(height):
        for x in range(width):
            pixels[x, y] = random.choice(palette)

    # 必ず全5色を少なくとも1ピクセル使うため、上端に5色を一列で配置
    # （これにより全ての色を確実に使用することを保証）
    for i, color in enumerate(palette):
        pixels[i, 0] = color  # 左上から5ピクセル分をパレット色にセット
    
    return img

def load_palette_yaml(filename):
    """
    ファイルからYAML形式のパレットを読み込む関数
    filename: 読み込みファイル名（例: "palette.yaml"）
    戻り値: [(R,G,B), (R,G,B), ...] の形式のリスト
    """
    with open(filename, "r") as f:
        palette_as_list = yaml.safe_load(f)
    # リストをタプルに変換する
    palette = [tuple(color) for color in palette_as_list]
    return palette