from jericho_agent.prepare_jericho_data import prepare_jericho_data
import random
def create_datasets(n_train, n_val, train_repeat, val_repeat):
   

    total_size = n_train + n_val
    
    print(f"🎲 Generating {total_size} tasks using prepare_jericho_data...")
    

    full_dataset = prepare_jericho_data(test_size=total_size, game_name="detective")
   
    all_tasks = full_dataset.get_data() 
    
    raw_train = all_tasks[:n_train]
    raw_val = all_tasks[n_train:]
    
 
    trainset = []
    for t in raw_train:
        task = t.copy()
        task['n_repeats'] = train_repeat      
        task['split'] = 'train'
        trainset.append(task)
        
   
    valset = []
    for t in raw_val:
        task = t.copy()
        task['n_repeats'] = val_repeat      
        task['split'] = 'val'
        valset.append(task)
        
    return trainset, valset

def create_datasets_multigame(
    game_configs: list[dict], 
    train_repeat: int = 1, 
    val_repeat: int = 3
):
   
    
    final_trainset = []
    final_valset = []
    
    print("🎲 Generating Multi-Game Datasets...")
    
    for config in game_configs:
        game_name = config["name"]
        n_train = config["n_train"]
        n_val = config["n_val"]
        total_needed = n_train + n_val
        
        print(f"  - Fetching {total_needed} tasks for game: {game_name.upper()}...")
        
       
        dataset = prepare_jericho_data(test_size=total_needed, game_name=game_name)
        all_tasks = dataset.get_data()
        
        if len(all_tasks) < total_needed:
            print(f"⚠️ Warning: Requested {total_needed} tasks for {game_name}, but only got {len(all_tasks)}. Using all available.")
          
            if len(all_tasks) <= n_val:
                raw_val = all_tasks
                raw_train = []
            else:
                raw_val = all_tasks[:n_val]
                raw_train = all_tasks[n_val:]
        else:
           
            raw_train = all_tasks[:n_train]
            raw_val = all_tasks[n_train : n_train + n_val]
            
        for t in raw_train:
            task = t.copy()
            task['n_repeats'] = train_repeat
            task['split'] = 'train'
            task['game'] = game_name 
            final_trainset.append(task)
            
        for t in raw_val:
            task = t.copy()
            task['n_repeats'] = val_repeat
            task['split'] = 'val'
            task['game'] = game_name
            final_valset.append(task)

   
    random.shuffle(final_trainset)
    
    
    print(f"✅ Multi-Game Dataset Created.")
    print(f"   Total Train: {len(final_trainset)} tasks (Mixed)")
    print(f"   Total Val:   {len(final_valset)} tasks (Mixed)")
    
    return final_trainset, final_valset
