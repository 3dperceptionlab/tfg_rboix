python3 -c "
import pickle
store = pickle.load(open('outputs/prueba_videos_val/embeddings_by_video/0001.pkl', 'rb'))
print(len(store), 'entries')
print(list(store.keys()))
"