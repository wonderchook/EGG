#!/usr/bin/env python
"""Train agents with Gumbel-Softmax and dump their emergent language"""

import torch
import torch.nn.functional as F
import egg.core as core
from egg.zoo.simple_autoenc.archs import Receiver, Sender
from egg.zoo.simple_autoenc.features import OneHotLoader
from collections import Counter

# Configuration - 10 concepts to communicate
n_features = 10
vocab_size = 15
max_len = 2
hidden = 32
embed = 16
n_epochs = 80

print(f"Training agents to communicate about {n_features} concepts")
print(f"Vocabulary: {vocab_size} symbols, Max message length: {max_len}\n")

# Create data loaders
train_loader = OneHotLoader(n_features=n_features, batch_size=64, batches_per_epoch=100)
test_loader = OneHotLoader(n_features=n_features, batch_size=64, batches_per_epoch=10, seed=7)

# Create agents
sender = Sender(n_hidden=hidden, n_features=n_features)
receiver = Receiver(n_features=n_features, n_hidden=hidden)

# Use Gumbel-Softmax instead of REINFORCE
sender = core.RnnSenderGS(sender, vocab_size, embed, hidden, cell='gru', max_len=max_len, temperature=1.0)
receiver = core.RnnReceiverGS(receiver, vocab_size, embed, hidden, cell='gru')

def loss_fn(sender_input, _message, _receiver_input, receiver_output, _labels, _aux_input):
    acc = (receiver_output.argmax(dim=1) == sender_input.argmax(dim=1)).detach().float()
    loss = F.cross_entropy(receiver_output, sender_input.argmax(dim=1), reduction="none")
    return loss, {"acc": acc}

game = core.SenderReceiverRnnGS(sender, receiver, loss_fn)
optimizer = torch.optim.Adam(game.parameters(), lr=0.001)

# Training loop
for epoch in range(1, n_epochs + 1):
    game.train()
    for batch_data, _ in train_loader:
        optimizer.zero_grad()
        loss, interaction = game(batch_data, batch_data, None)
        optimized_loss = loss.mean()
        optimized_loss.backward()
        optimizer.step()

    # Cool down temperature
    if epoch % 10 == 0:
        game.sender.temperature = max(0.5, game.sender.temperature * 0.9)

        # Evaluate
        game.eval()
        test_loss, test_acc, n = 0, 0, 0
        with torch.no_grad():
            for batch_data, _ in test_loader:
                loss, interaction = game(batch_data, batch_data, None)
                test_loss += loss.mean().item()
                test_acc += interaction.aux['acc'].mean().item()
                n += 1
        print(f"Epoch {epoch}: Loss={test_loss/n:.3f}, Acc={test_acc/n:.3f}, Temp={game.sender.temperature:.2f}")

# Dump the emergent language
print("\n" + "="*70)
print("EMERGENT LANGUAGE - What messages do agents use for each concept?")
print("="*70 + "\n")

game.eval()
messages = {}

with torch.no_grad():
    for i in range(n_features):
        concept = torch.zeros(1, n_features)
        concept[0, i] = 1.0

        # Get the message (deterministic at low temperature)
        loss, interaction = game(concept, concept, None)
        msg_tensor = interaction.message.argmax(dim=-1)

        if msg_tensor.dim() == 1:
            msg = msg_tensor.tolist()
        else:
            msg = msg_tensor[0].tolist()

        if isinstance(msg, int):
            msg = [msg]

        # Clean message (remove EOS=0 and after)
        clean = []
        for s in msg:
            if s == 0:
                break
            clean.append(s)

        messages[i] = tuple(clean) if clean else tuple()
        msg_str = " ".join(map(str, clean)) if clean else "<EOS only>"
        print(f"Concept {i:2d} → Message: [{msg_str}]")

# Analysis
print("\n" + "="*70)
print("LANGUAGE STATISTICS")
print("="*70)

all_syms = set()
for msg in messages.values():
    all_syms.update(msg)

print(f"\nSymbols used: {sorted(all_syms)}")
print(f"Vocabulary utilization: {len(all_syms)}/{vocab_size} symbols ({100*len(all_syms)/vocab_size:.0f}%)")

lengths = [len(m) for m in messages.values()]
print(f"\nMessage length: min={min(lengths)}, max={max(lengths)}, avg={sum(lengths)/len(lengths):.1f}")

sym_freq = Counter()
for msg in messages.values():
    sym_freq.update(msg)

if sym_freq:
    print(f"\nSymbol usage histogram:")
    max_freq = max(sym_freq.values())
    for sym in sorted(sym_freq.keys()):
        count = sym_freq[sym]
        bar = '█' * int(20 * count / max_freq)
        print(f"  Symbol {sym:2d}: {bar} ({count})")

# Check if protocol is compositional
print(f"\nUnique messages: {len(set(messages.values()))}/{n_features}")
if len(set(messages.values())) == n_features:
    print("✓ Each concept has a unique message (one-to-one mapping)")
else:
    print("✗ Some concepts share the same message")
