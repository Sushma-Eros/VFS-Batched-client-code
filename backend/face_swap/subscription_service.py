# =============================================================================
# SUBSCRIPTION CONFIGURATION
# =============================================================================
import requests

SUBSCRIPTION_API_URL = "https://apigateway.erosuniverse.com/api/v1"
SUBSCRIPTION_API_CLIENT = "CZgbPYnmcj5iyEH9tg0GYvB4lm9gGQ9qs6jQwllV"
SUBSCRIPTION_PUBLIC_KEY = "PKgbPYnmcj5iyEH9tg0GYvB4lm9gGQ9qs6jQwllV"

# Plan identifiers
PLAN_LITE = "Lite plan"
PLAN_BASIC = "Basic Plan"
PLAN_PLUS = "Plus Plan"
PLAN_PRO = "Pro Plan"

# Valid subscription plans (excluding Lite Plan for watermark logic)
VALID_SUBSCRIPTION_PLANS = [PLAN_BASIC, PLAN_PLUS, PLAN_PRO]

VALID_SUBSCRIPTION_PLANS_LIST = [PLAN_BASIC, PLAN_PLUS, PLAN_PRO, PLAN_LITE]

# Plans that should have watermarks (only Lite Plan)
WATERMARK_PLANS = [PLAN_LITE]
# Plans that should NOT have watermarks
NO_WATERMARK_PLANS = [PLAN_BASIC, PLAN_PLUS, PLAN_PRO]

# Credits per operation
CREDITS_PER_OPERATION = 1


# =============================================================================
# SUBSCRIPTION UTILITY FUNCTIONS
# =============================================================================

async def get_user_subscription_status(user_uuid: str) -> dict:
    """Get user's current subscription status"""
    try:
        headers = {
            'x-api-client': SUBSCRIPTION_API_CLIENT,
            'x-user-uuid': user_uuid,
            'x-public-key': SUBSCRIPTION_PUBLIC_KEY
        }

        response = requests.get(
            f"{SUBSCRIPTION_API_URL}/payments/subscription/status",
            headers=headers,
            timeout=10
        )
        response.raise_for_status()
        result = response.json()
        print(f"[SUBSCRIPTION] Result: {result}")

        if result.get("error_code"):
            print(f"[SUBSCRIPTION ERROR] API returned error: {result.get('message')}")
            return None

        # Handle different response structures
        if isinstance(result, dict):
            # Check if data has 'data' field and it's a list
            if 'data' in result and isinstance(result['data'], list) and len(result['data']) > 0:
                # API returns list of subscriptions, get the first active one
                subscription_data = result['data'][0]
                return subscription_data
            elif 'data' in result and isinstance(result['data'], dict):
                # Direct subscription data
                return result['data']
            else:
                # If data is directly the subscription info
                return result
        else:
            print(f"[SUBSCRIPTION ERROR] Unexpected response format: {type(result)}")
            return None

    except Exception as e:
        print(f"[SUBSCRIPTION ERROR] Failed to get subscription status: {e}")
        return None

async def get_user_credits_balance(user_uuid: str) -> dict:
    """Get user's current credits balance"""
    try:
        headers = {
            'x-api-client': SUBSCRIPTION_API_CLIENT,
            'x-user-uuid': user_uuid,
            'x-public-key': SUBSCRIPTION_PUBLIC_KEY
        }

        response = requests.get(
            f"{SUBSCRIPTION_API_URL}/wallet/credits/balance",
            headers=headers,
            timeout=10
        )
        response.raise_for_status()
        result = response.json()

        if result.get("error_code"):
            print(f"[CREDITS ERROR] API returned error: {result.get('message')}")
            return None

        # Handle different response structures
        if isinstance(result, dict):
            # Check if data has 'data' field and it's a list
            if 'data' in result and isinstance(result['data'], list) and len(result['data']) > 0:
                # API returns list of credit data, get the first one
                credit_data = result['data'][0]
                return credit_data
            elif 'data' in result and isinstance(result['data'], dict):
                # Direct credit data
                return result['data']
            else:
                # If data is directly the credit info
                return result
        else:
            print(f"[CREDITS ERROR] Unexpected response format: {type(result)}")
            return None

    except Exception as e:
        print(f"[CREDITS ERROR] Failed to get credits balance: {e}")
        return None

async def deduct_user_credits(user_uuid: str, amount: int, mini_app: str = "Face swap") -> dict:
    """Deduct credits from user's wallet"""
    try:
        headers = {
            'x-api-client': SUBSCRIPTION_API_CLIENT,
            'x-user-uuid': user_uuid,
            'x-public-key': SUBSCRIPTION_PUBLIC_KEY,
            'Content-Type': 'application/json'
        }

        data = {
            "amount": amount,
            "mini_app": mini_app
        }

        response = requests.post(
            f"{SUBSCRIPTION_API_URL}/wallet/credits/deduct",
            headers=headers,
            json=data,
            timeout=10
        )
        response.raise_for_status()
        result = response.json()

        if result.get("error_code"):
            print(f"[DEDUCTION ERROR] API returned error: {result.get('message')}")
            return {"success": False, "message": result.get("message")}

        return {"success": True, "data": result.get("data", {})}

    except Exception as e:
        print(f"[DEDUCTION ERROR] Failed to deduct credits: {e}")
        return {"success": False, "message": str(e)}

def should_add_watermark(subscription_data: dict) -> bool:
    """
    Determine if watermark should be added based on subscription plan.
    Returns True only for Lite Plan, False for all other plans.
    """
    if not subscription_data:
        # If we can't determine subscription, add watermark for safety
        return True

    product_info = subscription_data.get("product", {})
    plan_name = product_info.get("display_name", "")

    print(f"[SUBSCRIPTION] User plan: {plan_name}")

    # Add watermark ONLY for Lite Plan
    if plan_name == PLAN_LITE:
        print("[SUBSCRIPTION] Lite Plan detected - watermark WILL be added")
        return True
    else:
        print(f"[SUBSCRIPTION] {plan_name} detected - watermark will NOT be added")
        return False

async def check_user_subscription(user_uuid: str) -> bool:
    """
    Check if user has an active subscription with valid plan
    Returns True if user has active subscription with Basic/Plus/Pro plan, False otherwise
    """
    try:
        subscription_data = await get_user_subscription_status(user_uuid)

        # Check if user has a valid plan (Basic, Plus, Pro)
        product_info = subscription_data.get('product', {})
        print(f"[SUBSCRIPTION] Product info: {product_info}")
        plan_name = product_info.get('display_name', '')
        print(f"[SUBSCRIPTION] User plan: {plan_name}")

        if plan_name in VALID_SUBSCRIPTION_PLANS_LIST:
            print(f"[SUBSCRIPTION] Valid plan detected: {plan_name}")
            return True
        else:
            print(f"[SUBSCRIPTION] Invalid plan: {plan_name}")
            return False

    except Exception as e:
        print(f"[SUBSCRIPTION ERROR] Failed to check subscription: {e}")
        return False

async def validate_user_has_sufficient_credits(user_uuid: str, required_credits: int) -> bool:
    """Check if user has sufficient credits for the operation"""
    try:
        credits_data = await get_user_credits_balance(user_uuid)
        if not credits_data:
            return False

        available_credits = credits_data.get("available_credits", 0)
        print(f"[CREDITS] User {user_uuid} has {available_credits} credits, required: {required_credits}")

        return available_credits >= required_credits

    except Exception as e:
        print(f"[CREDITS ERROR] Failed to validate credits: {e}")
        return False






