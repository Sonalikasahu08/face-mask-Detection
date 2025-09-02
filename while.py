num=5
row=1
spaces=num//2
stars=1
while row<num+1:
    sp=0
    while sp<spaces:
        print(' ',end=" ")
        sp+=1
    st=0
    while st<stars:
        print('*',end=" ")
        st+=1
    print()
    if row<num//2+1:
        spaces -=1
        stars +=2
    else:
        spaces+=1
        stars-=2
    row+=1
        
    
    