"""Fail closed until the actual account's included-only SIWC permission is verified.

This module does not access credentials, register OAuth clients, or make requests.
An identity token or direct-use scope alone does not prove credits are disabled.
Do not replace this gate with a user-editable boolean or reuse Codex credentials.
"""
DOCS_URL = 'https://developers.openai.com/siwc/token-sharing-open-source'
USAGE_URL = 'https://chatgpt.com/settings/usage'
USER_GUIDE_URL = 'https://learn.chatgpt.com/docs/sign-in-with-chatgpt'

HOLD_REASON = (
    'GPT 분석 호출 보류: 이 앱에서 실제 ChatGPT 계정의 요금제·구독 사용 승인과 '
    '크레딧을 소비하지 않는 조건을 확인하지 못했습니다. '
    '로그인이나 구독 사용 권한만으로 추가 비용이 없다고 판단하지 않습니다. '
    'API 키, 크레딧 구매·소비, 자동 충전, 유료 대체 경로는 사용하지 않습니다.'
)

def verification_status():
    """Local implementation status, never a claim about the user's subscription."""
    return {
        'mode': 'included_chatgpt_usage_only',
        'account_verified': False,
        'oauth_permission_verified': False,
        'included_only_verified': False,
        'inference_enabled': False,
        'reason': HOLD_REASON,
    }

def require_verified_subscription():
    # No inference adapter exists in this release. Settings, env vars, cached
    # account labels and tokens from another client cannot enable paid calls.
    raise RuntimeError(HOLD_REASON)

def status_text():
    return (
        'ChatGPT 구독 연동 · 검증 대기\n\n'
        '공식 지원: 로컬 개인 프로젝트·오픈소스 앱과 적격 Plus·Pro 사용자. '
        '지원 여부는 실제 계정·워크스페이스·승인 권한에 따라 달라집니다.\n\n'
        '실제 계정 검증: 미완료\n'
        '이 앱의 OAuth 승인·토큰 발급: 미실행\n'
        '포함 사용량만 소비하는 조건: 미확인\n'
        'GPT 분석 호출: 차단됨\n\n'
        '공식 안내에는 구독 사용량 및 크레딧 사용 가능성이 함께 기재되어 있습니다. '
        '사용자가 말씀하신 크레딧 허용 설정은 없는 상태로 취급하며, '
        '설정이 없다는 사실을 크레딧 차단의 증거로 간주하지 않습니다.\n\n'
        '화면 분석·로컬 음성 전사·자동 PDF는 계속 사용할 수 있습니다. '
        '선택 구간의 검토 자료는 로컬 JSON으로 저장할 수 있습니다. '
        '저장 버튼은 자료를 외부로 전송하지 않습니다.'
    )
