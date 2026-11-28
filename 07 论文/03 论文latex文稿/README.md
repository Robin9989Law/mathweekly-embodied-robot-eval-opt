# 论文编译

## 环境

安装包含 XeLaTeX 和 `latexmk` 的 TeX Live（实测 TeX Live 2026），并确保系统中有 `Times New Roman`、`SimSun`（或 `Songti SC`）及中文无衬线字体（`SimHei` 或 `Noto Sans CJK SC`）。`main.tex` 会按可用字体自动选择中英文字体；缺少 Times New Roman/Courier New 时回退至 Liberation Serif/Mono，缺少 SimSun/Songti SC 时回退至 Noto Serif CJK SC。

## 编译

在本目录运行：

```sh
latexmk -xelatex -interaction=nonstopmode main.tex
# 或使用 Tectonic 的 XeTeX 引擎：
tectonic --keep-logs --keep-intermediates main.tex
```

`latexmk` 会自动调用 XeLaTeX 与 BibTeX 完成多轮编译以更新交叉引用和参考文献；PDF 输出为本目录下的 `main.pdf`。若需归档最终交付成稿，请将其同步复制到 `../04 PDF 成稿/具身智能机器人示范应用产品的评价与优化.pdf`。

清理编译中间文件时运行：

```sh
latexmk -C
```

请务必从本目录编译，以确保论文中指向各分题 `03 论文使用的图和表/` 的相对路径正确解析。
