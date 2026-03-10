## Selective prediction (minilm (onnx-int8))

Temperature T = 0.848; test ECE 0.0583 -> 0.0178 after scaling.

Threshold chosen on validation for >= 97% automated accuracy: **0.907**

| Split | Coverage (auto-resolved) | Accuracy on auto-resolved |
|---|---|---|
| valid | 89.4% | 97.10% |
| test | 90.5% | 96.38% |

## Most confused intent pairs on test (229 errors / 3080)

| Count | True intent | Predicted | Example |
|---|---|---|---|
| 7 | `pending_transfer` | `transfer_not_received_by_recipient` | Why is my transfer not done yet? |
| 6 | `why_verify_identity` | `verify_my_identity` | What is the need to verify my identity? |
| 4 | `card_arrival` | `card_delivery_estimate` | Is there a way to know when my card will arrive? |
| 4 | `fiat_currency_support` | `exchange_via_app` | How do I change currencies to euros? |
| 4 | `card_delivery_estimate` | `card_arrival` | my card was not in the mail again can you advise? |
| 4 | `pin_blocked` | `change_pin` | Will you reinstate my PIN? |
| 4 | `top_up_failed` | `top_up_reverted` | Why didn`t my topup go through? |
| 4 | `balance_not_updated_after_bank_transfer` | `transfer_not_received_by_recipient` | I transferred some money but I think it has gotten lost somewhere. |
| 3 | `wrong_amount_of_cash_received` | `declined_cash_withdrawal` | Why did I not get my cash back after I withdrew? |
| 3 | `top_up_reverted` | `top_up_failed` | The app wouldn't accept my top up. |
