# 阶段 0：分支与目录状态

日期：2026-12-14

## 1. 分支

| 项目 | 值 |
|---|---|
| 仓库 | `https://github.com/aiqidong812/perishable_pricing` |
| 起始分支 | `main` |
| 起始 commit（GitHub API 与本地 `rev-parse` 一致） | `daadefe4396b3245a4102701937b1eb7ada4ed77` |
| 新分支 | `assignment3` |
| 创建方式 | `git fetch --depth 1 origin main` 后 `git checkout -B assignment3 FETCH_HEAD` |
| 验证 | `git rev-parse HEAD` = `daadefe...`，与远端 `main` 相同 |

未从 `assignment2_review` 创建，也未修改 `assignment2_review` 的任何文件。

## 2. 目录

新增：

```text
src3/                       # 第三次作业算法代码（阶段 4 才写入模型）
experiments3/
  scripts/                  # 阶段 2 审计与试点脚本
  scripts/pilots/           # 被否决方案的复现脚本
  results/                  # 审计输出 CSV/JSON
paper3/figures/             # 第三次作业图（阶段 5）
reports3/                   # 本阶段报告
```

前两次作业目录未改动：`paper/`、`scripts/`、`data/`、`figures/`、`tests/` 保持 `main` 原样。

## 3. 必须先说明的仓库事实

`main` 目前**只包含第一次作业**：

- `paper2/`、`src2/`、`experiments2/` 在 `main` 上不存在（`Test-Path` 均为 False）；
- `README.md` 为 5,286 字符，未包含第二次作业说明；
- 第二次作业的最新成果在 `assignment2_review`（提交 `854ca3b`，文档同步后 `600bfeb`）。

因此本轮采用“**从 main 建分支、从 assignment2_review 只读审计**”的方式：

- 数据文件 `data/processed/bakery_pricing_log.csv` 在 `main` 与 `assignment2_review` 上 SHA256 相同（`BB8155CA...59F0B2`），可直接复用；
- 第二次作业的代码只用于阅读与复现审计，不复制、不修改、不回写；
- 第三次作业的新代码只写入 `src3/` 与 `experiments3/`。

这带来一个需要确认的结构问题：如果课程要求 `assignment3` 分支自身包含第二次作业源码与论文，则需要在 `assignment3` 上合并 `assignment2_review`（或只读快照）；当前按“独立分支 + 新目录”执行，未擅自合并。

## 4. 保护检查

- 未对 `paper2/`、`src2/`、`experiments2/` 执行写操作；
- 未对 `main` 提交；
- 第三次作业文件全部位于新目录；
- 阶段 2 脚本只读 `data/processed/bakery_pricing_log.csv`，输出写入 `experiments3/results/`。
