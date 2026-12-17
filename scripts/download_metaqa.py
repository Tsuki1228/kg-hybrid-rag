"""下载并解压 MetaQA 数据集到 data/MetaQA（仅取实验所需文件）.

用法::

    python scripts/download_metaqa.py --out data/MetaQA

数据来源：MetaQA (Zhang et al., AAAI 2018)，知识库与问答数据遵循 CC 许可。
脚本从 GitHub 镜像 ``fil2405/multi-hop-kgqa-pra`` 拉取原始数据文件；
若镜像不可用，也可从官方仓库 https://github.com/yuyuz/MetaQA 下载后手动放置。
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import urllib.request
import zipfile

MIRROR = "https://codeload.github.com/fil2405/multi-hop-kgqa-pra/zip/refs/heads/main"
NEED_SUFFIXES = (
    "kb.txt", "README.txt", "LICENSE.txt",
    "1-hop/vanilla/qa_test.txt", "1-hop/vanilla/qa_dev.txt",
    "1-hop/qa_test_qtype.txt", "1-hop/qa_dev_qtype.txt", "1-hop/ntm/qa_test.txt",
    "2-hop/vanilla/qa_test.txt", "2-hop/vanilla/qa_dev.txt", "2-hop/vanilla/qa_train.txt",
    "2-hop/qa_test_qtype.txt", "2-hop/qa_dev_qtype.txt", "2-hop/qa_train_qtype.txt", "2-hop/ntm/qa_test.txt",
    "3-hop/vanilla/qa_test.txt", "3-hop/vanilla/qa_dev.txt", "3-hop/vanilla/qa_train.txt",
    "3-hop/qa_test_qtype.txt", "3-hop/qa_dev_qtype.txt", "3-hop/qa_train_qtype.txt", "3-hop/ntm/qa_test.txt",
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/MetaQA")
    ap.add_argument("--zip", default=None, help="已下载的仓库 zip 路径（离线时使用）")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.zip:
        zf = zipfile.ZipFile(args.zip)
        zf = zipfile.ZipFile(io.BytesIO(zf.read()))
    else:
        print("下载镜像仓库压缩包 …")
        data = urllib.request.urlopen(MIRROR, timeout=180).read()
        print(f"下载完成：{len(data)/1e6:.1f} MB")
        zf = zipfile.ZipFile(io.BytesIO(data))
    n = 0
    for name in zf.namelist():
        if "dataset_raw_KG/" not in name or name.endswith("/"):
            continue
        rel = name.split("dataset_raw_KG/", 1)[1]
        if rel not in NEED_SUFFIXES:
            continue
        dst = os.path.join(args.out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with zf.open(name) as src, open(dst, "wb") as out:
            out.write(src.read())
        n += 1
    print(f"已解压 {n} 个文件到 {args.out}")


if __name__ == "__main__":
    main()
