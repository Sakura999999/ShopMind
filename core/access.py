"""可选 Bearer 身份映射。生产模式必须配置，开发模式限本机部署。"""
import hashlib
import hmac
import json
import os
import re


_STORE_SCOPE_RE = re.compile(r"^[1-9][0-9]*:[1-9][0-9]*$")


def identity(authorization):
    raw = os.getenv('SHOPMIND_API_TOKENS', '').strip()
    if not raw:
        if os.getenv('SHOPMIND_ENV', 'development') == 'production':
            raise ValueError('production 模式必须设置 SHOPMIND_API_TOKENS')
        return None
    entries = json.loads(raw)
    if not isinstance(entries, dict) or not entries:
        raise ValueError('SHOPMIND_API_TOKENS 必须为非空对象')
    for token, account in entries.items():
        if (
            len(token) < 24
            or not isinstance(account, dict)
            or not isinstance(account.get('user_id'), str)
            or not account['user_id']
            or account.get('role') not in ('user', 'admin', 'email_triage')
        ):
            raise ValueError('API Token 配置无效')
        if account.get('role') == 'email_triage':
            scopes = account.get('email_store_scopes')
            if (
                not isinstance(scopes, list)
                or not scopes
                or any(not isinstance(scope, str) or not _STORE_SCOPE_RE.fullmatch(scope) for scope in scopes)
            ):
                raise ValueError('API Token 配置无效')
    supplied = authorization[7:] if authorization.startswith('Bearer ') else ''
    digest = hashlib.sha256(supplied.encode()).digest()
    for token, account in entries.items():
        if hmac.compare_digest(hashlib.sha256(token.encode()).digest(), digest):
            return account
    return {}
