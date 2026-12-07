---
name: 邮件分类判定细则
description: 跨境电商客服邮件的意图分类判定口径与边界情况，供 /intent/classify 分类端点注入
keywords: 分类,意图,判定,退款,物流,拒付,投诉,classify,intent,refund,logistics,dispute
agents: classify
enabled: true
---

# 邮件分类判定细则

## 优先级判定口径
- 客户情绪只影响沟通方式，不单独决定优先级
- 优先级按资金、法律、安全风险和履约影响判断
- 一封邮件只设一个主意图，可有多个子标签

## 边界判定规则
- 必须理解否定句与上下文："I don't want a refund, I want an exchange" 归为换货（returns_refund/exchange），不是退款
- 只分析客户最新正文，不能被引用历史邮件误导
- 主题只是补充线索，正文才是主要依据
- 若邮件同时涉及多个问题，模型只负责判对 primary_category；分级由服务端按风险归并，模型不输出优先级

## 四类判定要点
- payment_dispute：拒付、支付争议、未授权扣款、向银行/卡组织申诉
- returns_refund：退货、退款、换货、尺码不合、质量缺陷、错发、损坏
- logistics：物流时效、无更新、丢件、改址、海关、自提、退回寄件人
- complaint_experience：服务态度、响应慢、包装、公开曝光、法律监管威胁
