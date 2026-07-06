import argparse
import asyncio
import json
from pathlib import Path

import edge_tts


BASE_PHRASES = [
    "口罩助手已启动",
    "欸",
    "请先说口罩助手",
    "请重新说一遍",
    "好的",
    "已完成",
    "开始检测",
    "停止检测",
    "语音提醒已开启",
    "语音提醒已关闭",
    "截图已保存",
    "未佩戴口罩",
    "请规范佩戴",
    "谢谢",
    "当前没有检测到人员",
]


def build_phrases(max_people):
    phrases = list(BASE_PHRASES)
    for total in range(1, max_people + 1):
        phrases.append(f"检测到{total}人，均已正确佩戴")
        for without_mask in range(0, total + 1):
            for incorrect in range(0, total - without_mask + 1):
                if without_mask == 0 and incorrect == 0:
                    continue
                phrases.append(
                    f"检测到{total}人，未戴{without_mask}人，不规范{incorrect}人"
                )
    return list(dict.fromkeys(phrases))


async def synthesize(text, output, voice, rate):
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await communicate.save(str(output))


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="voice_assets")
    parser.add_argument("--voice", default="zh-CN-XiaoxiaoNeural")
    parser.add_argument("--rate", default="+0%")
    parser.add_argument("--max-people", type=int, default=6)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {}
    for idx, phrase in enumerate(build_phrases(args.max_people), start=1):
        filename = f"voice_{idx:03d}.mp3"
        output = out_dir / filename
        if not output.exists():
            await synthesize(phrase, output, args.voice, args.rate)
        manifest[phrase] = filename

    manifest_path = out_dir / "voice_assets.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"generated {len(manifest)} voice assets in {out_dir.resolve()}")


if __name__ == "__main__":
    asyncio.run(main())
