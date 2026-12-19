---
name: email_reply_v1
description: 邮件回复规划分段映射，仅由 /intent/reply_plan 读取，不注入普通对话或分类
agents: email_reply
enabled: true
---

{
  "version": "email_reply_v1",
  "segments": {
    "damage": ["quality_defect", "damaged_item", "wrong_item", "missing_item"],
    "exchange": ["size_fit", "exchange"],
    "returns": ["no_longer_needed", "return_instructions", "return_shipping_fee"],
    "refund": ["refund_request", "refund_amount_dispute", "refund_status"],
    "tracking": ["no_tracking_update", "delay", "lost_parcel", "returned_to_sender", "customs", "pickup", "tracking_request", "delivery_estimate"],
    "coverage": ["shipping_coverage"],
    "address": ["address_change"],
    "complaint": ["service_attitude", "slow_response", "packaging", "unresolved_issue"]
  }
}
