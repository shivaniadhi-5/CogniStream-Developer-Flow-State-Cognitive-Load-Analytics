def vacuum_agent(percept):
    if percept =="Dirty":
        return "Suck"
    return "Move to next room"

room = input("Enter room condition Dirty or Clean: ")
print("Agent action:", vacuum_agent(room))