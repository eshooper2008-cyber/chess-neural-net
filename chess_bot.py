import torch
import json

device = 'cuda'

model = torch.nn.Sequential(
    torch.nn.Linear(769,256),
    torch.nn.ReLU(),
    torch.nn.Linear(256,256),
    torch.nn.ReLU(),
    torch.nn.Linear(256,1),
    torch.nn.Sigmoid()
)
model = model.to(device)

peices = 'rnbqkpPRNBQK'

def lich_to_x(line):
    data = line.split()[0].replace('/','')
    for d in '12345678':
        data = data.replace(d,'0 '*int(d))
    for p in peices:
        data = data.replace(p,f'{peices.index(p)+1} ')
    data = torch.tensor([int(d) for d in data.split()])
    data = torch.nn.functional.one_hot(data,13)
    data = data[:,1:]
    data = torch.flatten(data)
    turn = torch.tensor([line.split()[1]=='w'])
    data = torch.cat([data, turn])
    return data.float()

X, Y = [], []
for line in open(r"C:\Users\eshoo\chess_data.jsonl"):
    row = json.loads(line)

    best = row['evals'][0]
    for i in row['evals']:
        if i['depth'] > best['depth']:
            best = i
    deep = best['pvs'][0]

    if 'cp' in deep:
        cp = max(-2000, min(2000, deep['cp']))
    elif deep['mate'] > 0:
        cp = 2000
    else:
        cp = -2000

    X.append(lich_to_x(row['fen']))
    Y.append(cp / 250)

    if len(X) == 1_000_000:
        break

X = torch.stack(X).to(device)
Y = torch.sigmoid(torch.tensor(Y)).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)
loss_fn = torch.nn.BCELoss()

for step in range(100000):
    idx = torch.randint(0, len(X), (4096,), device=device)
    pred = model(X[idx]).squeeze(1)
    loss = loss_fn(pred, Y[idx])

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 500 == 0:
        print(step, loss.item())

torch.save(model.state_dict(), 'chess_model.pt')
