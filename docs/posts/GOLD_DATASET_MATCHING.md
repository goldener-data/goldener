# Spot a change in what customers buy together

![In two sets of 100 synthetic café baskets, the training set and the latest orders, each item sells exactly 50 times.](illustrations/matching-breakfast-baskets.png)

Your café app suggests a croissant when someone orders coffee. In the training data, 40 of 50 coffee orders included one. Coffee sales are steady. So are croissant sales. Would you still make the same suggestion?

Every new basket has an exact match in the training set. Even the average embedding is identical. What changed is how often customers buy each pair. `GoldMMDMatchingTool` can pick up that change by comparing the two distributions of embeddings.

## Compare the latest orders with the training set

Each synthetic basket holds one drink and one pastry. The four entries in its embedding stand for coffee, tea, croissant and muffin, in that order. A 1 means the item is in the basket. We include one row per order so the test sees how common each pairing is. Keeping only the four unique baskets would make the two inputs identical.

![The four basket embeddings and their counts. Coffee with a croissant and tea with a muffin each fall from 40 orders to 10. Coffee with a muffin and tea with a croissant each rise from 10 to 40.](figures/matching-basket-embeddings.png)

Save this as `check_baskets.py` in the repository root and run `uv run python check_baskets.py`.

```python
import torch

from goldener import GoldMMDMatchingTool

basket_types = torch.tensor(
    [
        [1.0, 0, 1, 0],
        [1.0, 0, 0, 1],
        [0.0, 1, 1, 0],
        [0.0, 1, 0, 1],
    ]
)
training_counts = torch.tensor([40, 10, 10, 40])
latest_counts = torch.tensor([10, 40, 40, 10])
training = basket_types.repeat_interleave(training_counts, dim=0)
latest = basket_types.repeat_interleave(latest_counts, dim=0)
assert torch.equal(training.mean(dim=0), latest.mean(dim=0))

tool = GoldMMDMatchingTool(generator=torch.Generator().manual_seed(42))
tool.fit(training)
result = tool.match(latest)
print(f"mmd2={result['mmd2']:.4f}, p_value={result['p_value']:.2f}")
```

`fit` stores a copy of the training vectors. `match` returns one result for the whole comparison. This run prints `mmd2=0.0557, p_value=0.01`.

## What changed if the averages stayed the same?

Plot the coffee entry on the horizontal axis and the croissant entry on the vertical axis. Those two coordinates uniquely identify each basket type because every order has one drink and one pastry. The test uses all four entries.

![Training and latest embeddings occupy the same four corners and share a mean of (0.5, 0.5). The two corners with 40 orders switch from the lower left and upper right to the upper left and lower right.](figures/matching-basket-locations.png)

Look at the top right. Coffee with a croissant stays at (1, 1), but the number of orders there drops from 40 to 10. The diamond in the middle stays put.

`mmd2` is the squared maximum mean discrepancy. By default, the tool gives each pair of baskets a similarity of `exp(-cosine_distance)`. Identical baskets score 1, baskets sharing one item score about 0.61, and baskets sharing neither score about 0.37.

The tool adds the two within-group averages, including comparisons of each basket with itself, and subtracts twice the average similarity across groups. Here, two baskets from the same group are more likely to match exactly than one basket from each group.

How unusual is that gap? The tool pools the 200 baskets and randomly divides them back into two groups of 100, keeping each basket intact. None of the 99 random divisions produced a discrepancy as large as the original. Counting the original division gives a permutation `p_value` of 1 in 100, the smallest possible with the default settings.

Only 10 of the latest 50 coffee orders included a croissant. A rule that suggests a croissant with coffee and a muffin with tea would have matched **80 of 100 training baskets and 20 of 100 recent baskets**. We can calculate that drop from the pair counts. The test alone tells us neither the cause of the shift nor how well a trained model performs.

Try a smaller change. Replace the `latest_counts` line with `latest_counts = torch.tensor([35, 15, 15, 35])` and rerun the script. Every item still sells 50 times. This time the p-value is 0.77. A gap that size is common in the shuffled groups, so this run gives little evidence of a shift. It doesn't prove the two populations are identical.

## Check your own recommender

Use the same encoder and preprocessing for both sets. Supply two floating-point tensors with one row per basket and the same feature width. Row counts can differ. Fit once, then call `match` on each new batch to compare it with the same reference. For large sets, take representative samples first. Memory for the pairwise comparisons grows quadratically with the combined row count.

The permutation test assumes that if the populations were the same, you could swap group memberships freely. Repeated orders from the same customer can break that assumption. Try sampling one basket per customer, with separate customers in each group.

If you see a small p-value, look at the orders behind it. Check for a new breakfast deal or a change in checkout logging, then evaluate the current model on recent held-out orders before deciding whether to retrain.
