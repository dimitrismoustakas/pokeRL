import torch

from pokerl.model.heads import OpponentIntentHead


def test_opponent_intent_selected_rows_match_dense_gradients() -> None:
    head = OpponentIntentHead(
        context_dim=6,
        pokemon_dim=4,
        num_moves=11,
        num_species=13,
        hidden_dim=8,
    )
    context = torch.randn(3, 6, requires_grad=True)
    opponent_team = torch.randn(3, 6, 4)
    opponent_active = torch.randn(3, 2, 4)
    own_active = torch.randn(3, 2, 4)
    opponent_mask = torch.tensor(
        [
            [False, False, False, False, True, True],
            [False, False, False, False, False, False],
            [False, False, False, True, True, True],
        ]
    )

    inputs = (context, opponent_team, opponent_active, own_active, opponent_mask)
    rows = {
        "kind": torch.tensor([1, 3]),
        "move": torch.tensor([0, 2, 5]),
        "target": torch.tensor([2, 5]),
        "switch_species": torch.tensor([4]),
        "tera_use": torch.tensor([1, 2]),
        "tera_slot": torch.tensor([2]),
    }
    all_rows = {
        name: torch.arange(3 if name.startswith("tera_") else 6) for name in rows
    }
    dense = head(*inputs, rows=all_rows)
    selected = head(*inputs, rows=rows)
    expected = {name: dense[name][idx] for name, idx in rows.items()}
    for name in rows:
        torch.testing.assert_close(selected[name], expected[name])

    def gradients(scores):
        loss = sum(values.square().sum() for values in scores.values())
        return torch.autograd.grad(loss, (context, *head.parameters()))

    torch.testing.assert_close(gradients(selected), gradients(expected))
