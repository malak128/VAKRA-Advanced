# Member 2: dense retrieval results (dev, 331 tasks)

| Run | All-Gold@10 | All-Gold@20 | All-Gold@50 | Recall@20 | MRR@20 |
|---|---:|---:|---:|---:|---:|
| BM25-split (Member 1 baseline) | 70.39% | 81.87% | 93.66% | 84.74% | 0.4933 |
| bge_base_full | 79.76% | 87.61% | 97.58% | 91.19% | 0.6200 |
| bge_small_default | 77.34% | 87.61% | 96.37% | 90.74% | 0.5826 |
| bge_small_ft_s1 | 89.12% | 94.26% | 99.40% | 95.67% | 0.7360 |
| bge_small_ft_s42 | 87.92% | 93.96% | 99.09% | 95.52% | 0.7380 |
| bge_small_noprefix | 76.44% | 87.31% | 95.77% | 90.13% | 0.5574 |
| bge_small_text_full | 80.06% | 86.71% | 96.68% | 90.43% | 0.5853 |
| bge_small_text_name | 66.77% | 76.13% | 91.24% | 79.41% | 0.4625 |
| bge_small_text_name_desc | 79.46% | 87.31% | 96.07% | 90.58% | 0.5878 |
| minilm_full | 75.83% | 84.29% | 93.96% | 87.11% | 0.5762 |

Fine-tuned over 2 seeds: All-Gold@20 mean 94.11% ± 0.21 (std).

## Head-to-head at k=20: `bge_small_ft_s1` vs BM25-split

- both right: 266
- dense right, BM25 wrong: 46
- BM25 right, dense wrong: 5
- both wrong: 14
- oracle (either right): 95.77%  ← upper bound a hybrid could reach

### Examples: dense right, BM25 wrong

- **Q:** Calculate the percentage of cars that belong to the origin country of Chevrolet Malibu.  
  gold: `get_country_by_car_name, get_percentage_produced_in_usa`  
  dense top-3: `get_percentage_produced_in_usa, get_percentage_cars_by_country, get_percentage_produced_in_country`  
  BM25 top-3: `get_percentage_cars_by_country_displacement_ratio, get_percentage_produced_in_country, get_percentage_cars_by_country`
- **Q:** In the state of Connecticut, what is the average number of Black students per year who were bachelor's/equivalent-seeking cohort at 4-year institutions between 2002 to 2005 in the institution with the highest percent rank for freshman retention percentage within the sector?  
  gold: `get_avg_grad_cohort, get_highest_retain_percentile_institution`  
  dense top-3: `get_state_institution_by_year_control, get_avg_grad_cohort, get_count_distinct_institutions`  
  BM25 top-3: `get_institution_state_appr_value, get_count_institutions_awards_per_natl_value, get_percentage_2year_graduates`
- **Q:** For all the referees, who became a hall of famer in the 1970s? What's his hofID?  
  gold: `get_inductees_by_category_year_range`  
  dense top-3: `get_hof_inductees_by_year, get_inductees_by_category_year_range, get_hof_inductees_nicknames_by_year`  
  BM25 top-3: `get_average_bmi_hof_players, get_distinct_names_hof_unknown_shoot_catch, get_hof_inductees_nicknames_by_year`
- **Q:** Which team recorded the most number of road victories in 2005? Indicate the team ID.  
  gold: `get_team_highest_regular_wins`  
  dense top-3: `get_team_with_highest_total_wins, get_team_highest_regular_wins, get_team_name_by_year`  
  BM25 top-3: `get_goalie_team_id, get_distinct_years_for_goalies_in_league_with_non_null_sa, get_top_goalie_by_coaching_experience`
- **Q:** What is the power play percentage of the team with the most number of loses?  
  gold: `get_highest_ppg_ppc_ratio`  
  dense top-3: `get_team_with_highest_ppc_among_specified, get_highest_ppg_ppc_ratio, get_ppg_to_ppc_ratio`  
  BM25 top-3: `get_ppg_to_ppc_ratio, get_team_with_highest_ppc_among_specified, get_best_save_percentage_goalie`

### Examples: BM25 right, dense wrong

- **Q:** What is the name of the station that is less used by customers who borrow bikes from? Indicate when was the station installed.  
  gold: `get_most_popular_start_station_by_subscription`  
  dense top-3: `get_station_names_by_installation_date_city, get_station_details, get_stations_with_no_bikes_available`  
  BM25 top-3: `get_max_bikes_available_time, get_sum_bikes_available_coordinates, get_most_popular_start_station_city`
- **Q:** Please list the movies rated by the user who created the movie list "250 Favourite Films".  
  gold: `get_movie_titles_from_list`  
  dense top-3: `get_user_movie_ratings, get_movies_rated_by_critics, get_user_list_movie_number_top_ratings`  
  BM25 top-3: `get_user_count_by_list_followers_and_year, get_first_non_subscriber_list_creator, get_user_ids_by_list_comments`
- **Q:** How many objects are there in the attribute class id with the highest number of objects?  
  gold: `get_image_with_most_attribute_classes`  
  dense top-3: `get_highest_attribute_count_object_sample_id, get_count_attribute_class_ids, get_count_obj_samples_by_att_class`  
  BM25 top-3: `get_highest_height_object_class, get_image_ids_with_object_count, get_highest_width_object_sample_id`
- **Q:** What is the title with the highest price published by the publisher with ID 877?  
  gold: `get_avg_ytd_sales_by_publisher, get_most_expensive_title_by_publisher`  
  dense top-3: `get_most_expensive_title_by_publisher, get_most_expensive_book_publisher, get_top_publisher_by_year`  
  BM25 top-3: `get_most_expensive_title_by_publisher, get_titles_publisher_price_by_notes, get_most_expensive_book_publisher`
- **Q:** Which season played the highest number of matches at the venue name of the city of M Chinnaswamy Stadium?  
  gold: `get_city_name_by_venue_name, get_top_season_by_venue, get_venue_names_by_city`  
  dense top-3: `get_top_season_by_venue, get_most_matches_venue, get_most_recent_match_venue`  
  BM25 top-3: `get_venue_match_percentage, get_sum_matches_by_venue, get_average_win_margin_by_venue`

### Examples: both wrong

- **Q:** In total, how many Hispanic male students graduated from the institute that is harder to graduate for a bachelor between Amridge University and Auburn University?  
  gold: `get_sum_grad_cohorts_institution, get_top_institution`  
  dense top-3: `get_count_graduates_by_gender_race_institution_cohort, get_count_graduates_by_year_gender_race_institution, get_sum_graduates`  
  BM25 top-3: `get_graduation_rate_comparison, get_distinct_control_level_max_student_count, get_institutions_above_graduation_threshold`
- **Q:** How many OPPO users participated in events which were held around 12 AM on 1st May,2016?  
  gold: `get_device_count_by_brand_and_date`  
  dense top-3: `get_count_app_events_by_date_status_group, get_count_app_events_by_timestamp_status_location, get_event_count`  
  BM25 top-3: `get_percentage_devices_in_group_on_date, get_active_app_events_count, get_event_count_by_year_phone_brand`
- **Q:** How many courses are there for basic or medium undergraduate courses taught by the faculty member who is teaching the most courses?  
  gold: `get_count_courses_by_level, get_top_teacher_by_course_count`  
  dense top-3: `get_course_level_with_most_instructors, get_most_taught_courses_by_level, get_top_teacher_by_course_count`  
  BM25 top-3: `get_professor_position_most_taught_courses, get_most_taught_courses_by_level, get_professor_with_most_courses`
- **Q:** How many basic and medium undergraduate courses are taught by the faculty member who is teaching the most courses?  
  gold: `get_course_count_by_level, get_top_teacher_by_course_count`  
  dense top-3: `get_course_level_with_most_instructors, get_most_taught_courses_by_level, get_top_teacher_by_course_count`  
  BM25 top-3: `get_most_taught_courses_by_level, get_professor_position_most_taught_courses, get_most_frequently_taught_course_between_two`
- **Q:** How many trains that have 2 or less cars and are running west have double sided cars in the 3rd position?  
  gold: `get_count_train_ids_by_position_direction_sides, get_directions_trains_max_position`  
  dense top-3: `get_count_trains_direction_position_sides, get_count_trains_with_long_cars_in_direction, get_count_trains_by_direction_and_min_cars`  
  BM25 top-3: `get_directions_trains_max_position, get_percentage_trains_min_position_directions, get_count_cars_with_shapes_in_direction`

