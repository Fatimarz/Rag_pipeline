import streamlit as st
from database import get_index
from embeddings import embed
from query import ask, ask_stream

st.header('Lets Chat !!') 
query=st.chat_input('Ask Anything...')
def get_file():
    uploaded=st.file_uploader('Upload a PDF', type='PDF')
    return uploaded  


@st.cache_resource
def load_index(path):
    return get_index(path, embed(), index_root="indexes")


file=get_file()
if file:
    path=f"data/{file.name}"
    with open(path, 'wb') as f:
        f.write(file.getbuffer())
    st.write('saved:', path)


    db=load_index(path)
    st.write('Index Loaded !!')

    if 'messages' not in st.session_state:
        st.session_state['messages']=[]

    for msg in st.session_state['messages']:
        st.chat_message(msg['role']).write(msg['content'])

    if query:

        found=[]
        st.chat_message('user').write(query)
        with st.spinner('Searching...'):
            answer=st.chat_message('assistant').write_stream(ask_stream(db, query, found))
            st.caption(f"Top pages searched: {list(dict.fromkeys(found))[:3]}")
        st.session_state["messages"].append({"role":"user","content":query})
        st.session_state['messages'].append({'role':'assistant','content':answer})





