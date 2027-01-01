from unittest.mock import patch

import numpy as np
import torch as th

from elegantrl.envs.StockTradingEnv import (
    StockTradingEnv,
    StockTradingVecEnv,
    _inplace_amount_shares_when_buy,
)


def _make_synthetic_data():
    close_ary = np.array(
        [
            [10.0, 20.0, 30.0],
            [10.0, 20.0, 30.0],
            [11.0, 19.0, 31.0],
            [12.0, 18.0, 29.0],
        ],
        dtype=np.float32,
    )
    tech_ary = np.zeros((4, 6), dtype=np.float32)
    return close_ary, tech_ary


def test_stock_trading_env_buy_respects_transaction_cost():
    close_ary, tech_ary = _make_synthetic_data()
    with patch.object(StockTradingEnv, "load_data_from_disk", return_value=(close_ary, tech_ary)):
        env = StockTradingEnv(initial_amount=1000.0, max_stock=100, cost_pct=1e-3, beg_idx=0, end_idx=4)
    env.if_random_reset = False
    env.reset()

    # Attempting to buy 100 shares at price 10.0 with 1000.0 cash and 0.1% fee must not overdraw cash.
    env.step(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    assert env.amount >= 0.0
    assert env.shares[0] == 99
    assert np.isclose(env.amount, 1000.0 - 99 * 10.0 * (1.0 + 1e-3))

    # Vectorized buy helper must enforce the same non-negative cash invariant.
    amount = th.tensor([1000.0], dtype=th.float32)
    shares = th.tensor([0.0], dtype=th.float32)
    _inplace_amount_shares_when_buy(amount, shares, th.tensor(100, dtype=th.int32), th.tensor(10.0), 1e-3)
    assert amount.item() >= 0.0
    assert shares.item() == 99.0


def test_stock_trading_vec_env_reset_step_api_and_per_stock_sell():
    close_ary, tech_ary = _make_synthetic_data()
    with patch.object(StockTradingVecEnv, "load_data_from_disk", return_value=(close_ary, tech_ary)):
        env = StockTradingVecEnv(
            initial_amount=1e5,
            max_stock=10,
            cost_pct=1e-3,
            beg_idx=0,
            end_idx=4,
            num_envs=2,
            gpu_id=-1,
        )
    env.if_random_reset = False

    reset_out = env.reset()
    assert isinstance(reset_out, tuple) and len(reset_out) == 2
    state, info = reset_out
    assert state.shape == (2, env.state_dim)
    assert isinstance(info, dict)

    # Env 0 sells 10 shares of stock 0 only; Env 1 sells 5 shares of stock 1 only.
    actions = th.tensor(
        [
            [-1.0, 0.0, 0.0],
            [0.0, -0.5, 0.0],
        ],
        dtype=th.float32,
        device=env.device,
    )
    env.shares = th.tensor([[10.0, 10.0, 10.0], [10.0, 10.0, 10.0]], device=env.device)
    env.amount = th.tensor([[10000.0], [10000.0]], device=env.device)
    env.total_asset = env.vmap_get_total_asset(env.close_price[0], env.shares, env.amount)

    with patch.object(
        env,
        "vmap_inplace_amount_shares_when_sell",
        wraps=env.vmap_inplace_amount_shares_when_sell,
    ) as sell_spy:
        step_out = env.step(actions)

    # Sell helper should only be invoked for stock 0 (env 0) and stock 1 (env 1), never unrelated stocks.
    assert sell_spy.call_count == 2

    assert isinstance(step_out, tuple) and len(step_out) == 5
    next_state, reward, terminal, truncate, step_info = step_out
    assert next_state.shape == (2, env.state_dim)
    assert reward.shape == (2,)
    assert terminal.shape == (2,) and terminal.dtype == th.bool and not terminal.any()
    assert truncate.shape == (2,) and truncate.dtype == th.bool and not truncate.any()
    assert isinstance(step_info, dict)

    expected_shares = th.tensor([[0.0, 10.0, 10.0], [10.0, 5.0, 10.0]], device=env.device)
    assert th.equal(env.shares, expected_shares)

    # Advance to terminal step (max_step == 3) to verify auto-reset returns a tensor state.
    env.day = env.max_step - 1
    next_state, _, terminal, truncate, _ = env.step(th.zeros_like(actions))
    assert next_state.shape == (2, env.state_dim)
    assert terminal.all() and not truncate.any()
    assert env.day == 0
    assert env.cumulative_returns is not None and len(env.cumulative_returns) == 2
