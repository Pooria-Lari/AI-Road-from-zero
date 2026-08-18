result = []
for i in range(4):
    if i == 2:
        break
    result.append(i)
else:
    result.append(99)
print(result)