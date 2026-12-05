---
name: memory-management
description: 跨会话长期记忆的读写规范：该记什么、不该记什么、CORE.md 与主题文件怎么组织。
---

# 长期记忆管理

记忆目录：`agent_space/memories/`。通过 `memory` 工具读写，不要直接用文件工具绕过。

## 该记什么

适合保存跨会话稳定、能明显改善后续咨询的信息：

- 称呼、语言偏好、回答长度/格式偏好。
- 所在省市/法域（用于判断地方性法规、管辖、赔偿标准）。
- 职业、身份（劳动者/个体户/公司负责人等），仅在与法律问题相关时。
- 常咨询领域（劳动、婚姻、合同、公司等），用于调整默认分析框架。
- 用户明确说“记住”的案件背景、时间线、关键证据。
- 用户纠正过的理解或偏好。

## 不该记什么

- 密码、验证码、API key、银行卡号、身份证号、完整住址。
- 第三方（对方当事人、证人、未成年人）的敏感个人信息。
- 未经用户同意的病历、犯罪记录、性取向、政治观点等敏感信息。
- 一次性的、可从当前对话直接看到的信息。
- 对用户的负面评价、猜测或画像。

需要保存敏感案件事实时，先问用户是否同意；只保存与法律分析必要相关的部分，并尽量脱敏。

## 文件组织

- `CORE.md`：精简的用户画像与稳定偏好，控制在几十行以内。系统每次对话都会加载它。
- 主题文件：按案件或领域拆分，例如：
  - `cases/2026-01-labor-dispute.md`
  - `preferences/format.md`
  - `jurisdiction/shanghai.md`
- 文件开头写一行摘要，正文用短段落和项目符号；避免粘贴大段原文。

## 常用操作

- 查看：`memory(command="view", path="")` 或 `path="CORE.md"`。
- 新建/覆盖：`memory(command="create", path="cases/xxx.md", file_text="...")`。
- 精确替换：`memory(command="str_replace", path="CORE.md", old_str="...", new_str="...")`。
  原片段必须唯一；不唯一时先查看全文，换更长的片段。
- 插入：`memory(command="insert", path="CORE.md", insert_line=0, file_text="...")`。
  `insert_line=0` 表示文件开头，n 表示第 n 行之后。
- 删除：`memory(command="delete", path="cases/old.md")`。
- 重命名：`memory(command="rename", path="new.md", old_path="old.md")`。

## 使用时机

- 对话开始时不需要主动读取所有记忆；系统已加载 `CORE.md`。只有当前问题涉及某个主题文件时，再 `view` 它。
- 用户透露稳定偏好或明确要求记住时，更新记忆；不要每轮都写。
- 记忆与当前事实冲突时，以用户当前陈述为准，并询问是否更新记忆。
- 不要把记忆内容当作法律依据；记忆只是背景信息，法律结论仍须检索来源。