#!/usr/bin/env python
"""Train agents and dump their emergent language"""

import sys
import torch
import torch.nn.functional as F
import egg.core as core
from egg.zoo.simple_autoenc.archs import Receiver, Sender
from egg.zoo.simple_autoenc.features import OneHotLoader
from collections import Counter

# Configuration
n_features = 10
vocab_size = 20
max_len = 2
hidden = 32
embed = 16
n_epochs = 100

# Create data loaders
train_loader = OneHotLoader(n_features=n_features, batch_size=64, batches_per_epoch=100)
test_loader = OneHotLoader(n_features=n_features, batch_size=64, batches_per_epoch=10, seed=7)

# Create agents
sender = Sender(n_hidden=hidden, n_features=n_features)
receiver = Receiver(n_features=n_features, n_hidden=hidden)

sender = core.RnnSenderReinforce(sender, vocab_size, embed, hidden, cell='gru', max_len=max_len)
receiver = core.RnnReceiverDeterministic(receiver, vocab_size, embed, hidden, cell='gru')

def loss_fn(sender_input, _message, _receiver_input, receiver_output, _labels, _aux_input):
    acc = (receiver_output.argmax(dim=1) == sender_input.argmax(dim=1)).detach().float()
    loss = F.cross_entropy(receiver_output, sender_input.argmax(dim=1), reduction="none")
    return loss, {"acc": acc}

game = core.SenderReceiverRnnReinforce(
    sender, receiver, loss_fn, sender_entropy_coeff=0.05
)

optimizer = torch.optim.Adam(game.parameters(), lr=0.001)

# Simple training loop
print(f"Training {n_epochs} epochs...")
for epoch in range(1, n_epochs + 1):
    game.train()
    for batch_data, _ in train_loader:
        optimizer.zero_grad()
        loss, interaction = game(batch_data, batch_data, None)
        optimized_loss = loss.mean()
        optimized_loss.backward()
        optimizer.step()

    if epoch % 10 == 0:
        # Evaluate
        game.eval()
        test_loss, test_acc, n = 0, 0, 0
        with torch.no_grad():
            for batch_data, _ in test_loader:
                loss, interaction = game(batch_data, batch_data, None)
                test_loss += loss.mean().item()
                test_acc += interaction.aux['acc'].mean().item()
                n += 1
        print(f"Epoch {epoch}: Test Loss={test_loss/n:.3f}, Test Acc={test_acc/n:.3f}")

# Now dump the messages
print("\n" + "="*70)
print("EMERGENT LANGUAGE")
print("="*70)

game.eval()
messages = {}

with torch.no_grad():
    for i in range(n_features):
        concept = torch.zeros(1, n_features)
        concept[0, i] = 1.0

        # Get message (run 10 times to check consistency)
        all_msgs = []
        for _ in range(10):
            loss, interaction = game(concept, concept, None)
            msg_tensor = interaction.message.argmax(dim=-1)  # Shape: (batch, length)

            if msg_tensor.dim() == 1:
                msg = msg_tensor.tolist()
            else:
                msg = msg_tensor[0].tolist()

            # Ensure msg is a list
            if isinstance(msg, int):
                msg = [msg]

            # Clean message (remove EOS and after)
            clean = []
            for s in msg:
                if s == 0:
                    break
                clean.append(s)
            all_msgs.append(tuple(clean) if clean else tuple())

        # Most common message
        most_common = Counter(all_msgs).most_common(1)[0][0]
        messages[i] = most_common
        msg_str = " ".join(map(str, most_common)) if most_common else "<empty>"
        print(f"Concept {i}: [{msg_str}]")

# Analysis
print("\n" + "="*70)
print("ANALYSIS")
print("="*70)

all_syms = set()
for msg in messages.values():
    all_syms.update(msg)

print(f"Symbols used: {sorted(all_syms)}")
print(f"Vocabulary utilization: {len(all_syms)}/{vocab_size} ({100*len(all_syms)/vocab_size:.0f}%)")

lengths = [len(m) for m in messages.values()]
print(f"Message lengths: min={min(lengths)}, max={max(lengths)}, avg={sum(lengths)/len(lengths):.1f}")

sym_freq = Counter()
for msg in messages.values():
    sym_freq.update(msg)

print(f"\nSymbol frequencies:")
for sym in sorted(sym_freq.keys()):
    print(f"  {sym:2d}: {'█' * sym_freq[sym]} ({sym_freq[sym]})")
