from chatbot_base import ChatbotBase
import pandas as pd
import numpy as np
import re
import random
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from nltk.tokenize import word_tokenize
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from keybert import KeyBERT
from setfit import SetFitModel
from datetime import datetime
import os 
import json


class MyChatbot(ChatbotBase):
    def __init__(self):
        ChatbotBase.__init__(self, name="'App - Developer Helper'")
        self.model = SetFitModel.from_pretrained("ckpt/", local_files_only=True)
        self.kw_model = KeyBERT()
        self.stemmer = SnowballStemmer('english')
     
        # import the cleaned datasets 
        self.Android_df = pd.read_csv(r'Datasets\New googleplaystore.csv')
        self.Android_review_df = pd.read_csv(r'Datasets\googleplaystore_user_reviews.csv')
        self.Apple_df = pd.read_csv(r'Datasets\New AppleStore.csv')
        self.Apple_des_df = pd.read_csv(r'Datasets\New appleStore_description.csv')
        
        self.sid = SentimentIntensityAnalyzer()

        # clean the .csv data again
        self.Android_data_clean()
        self.Apple_data_clean()

        # collect the column names of 'New appleStore_description.csv'
        self.Apple_des_column_names = ["id","track_name","size_bytes","app_desc"]
        # self.Apple_des_df['cleaned_app_desc'] = self.Apple_des_df["app_desc"].apply(self.stem_words)
        
        # Processed the app description with Tf - IDF model
        self.vectorizer, self.app_desc_matrix = self.app_desc_to_tfidf(self.Apple_des_df)
        self.vectorizer_categories, self.categories_matrix = self.categories_to_tfidf(self.Android_df)
        # print(self.app_desc_matrix)

        # create list of labels(column name) for Android
        self.Android_label_list = self.Android_df.columns.to_list()[1:-2] # delete the first column "app" and the last 2 column
        self.Android_label_list = list(map(str.lower, self.Android_label_list))

        # print(self.Android_label_list)
        
        # create list of labels(column name) for Apple
        self.Apple_label_list = self.Apple_df.columns.to_list()[1:]
          
        # create dict of Android user_group_description
        self.user_group_description_dict_Android = {

                "ART_AND_DESIGN": r"Overall, the users of Art and Design apps are a creative and visually-oriented group, primarily composed of younger individuals who have a strong desire for self-expression and artistic creation. They use these apps to customize and create unique works of art, which they often share on social media to showcase their individuality. In terms of user experience, they tend to seek easy-to-use yet creatively rich design tools that allow them to freely express themselves in their artistic endeavors.",
                "AUTO_AND_VEHICLES": r"The AUTO AND VEHICLES category targets a wide range of users, but they all share a common interest in improving their driving experience, ensuring the health and safety of their vehicles, and making informed decisions about car purchases. These users are practical, safety-conscious, and often tech-savvy, looking for tools that integrate seamlessly into their daily lives, whether its through enhanced driving convenience or car maintenance management.",
                "BEAUTY": r"The Beauty app category attracts a diverse group of users, primarily women, who are highly interested in enhancing their appearance, maintaining healthy skin, exploring fashion trends, and improving their overall wellness. These users are tech-savvy, social media-conscious, and motivated by self-care, personal expression, and staying up-to-date with beauty and fashion trends. They seek convenient tools to enhance their beauty routines, improve their selfies, and discover new fashion ideas, with an increasing focus on natural and holistic beauty solutions.",
                "BOOKS_AND_REFERENCE": r"The BOOKS AND REFERENCE category serves a wide range of users, from avid readers of all genres to students, professionals, and religious readers. These users are tech-savvy and prefer digital reading solutions for their convenience, portability, and customization. They are interested in accessing both free and premium content across various formats (eBooks, audiobooks, reference tools) and prioritize platforms that allow for easy discovery of new material. Whether they are reading for personal enjoyment, academic purposes, or spiritual growth, these users seek platforms that offer a variety of content types and support a seamless reading experience across devices.",
                'BUSINESS': r"The BUSINESS app category primarily caters to entrepreneurs, business owners, and professionals looking to network, collaborate, and grow their businesses. Users in this category are motivated by professional development, business growth, and global connectivity. They actively participate in events, seek mentorship, and use live-streaming tools to engage with their audience and promote their brands. These users value networking opportunities and need apps that help them access resources, connect with peers, and stay informed about the latest industry trends and events.",
                'COMICS': r"The COMICS app category caters to a wide range of comic book enthusiasts, from superhero fans to webcomic and graphic novel readers. The primary users are passionate about exploring various genres, whether it's superhero comics, indie webcomics, or graphic novels. They are likely tech-savvy, enjoy interactive platforms, and value easy access to a large catalog of content. Subscription services like Marvel Unlimited and DC Comics are popular with those seeking a vast library of comics, while platforms like LINE Webtoon and Tapas attract users looking for creative and diverse webcomics. These users are highly engaged with their comic apps, often participating in communities, leaving feedback, and sharing their favorite stories..",
                'COMMUNICATION': r"The COMMUNICATION app category serves a diverse range of users, from gamers and community builders to corporate employees and casual internet users. Users in this category are looking for apps that facilitate real-time communication, whether for gaming, work collaboration, chat with friends or personal messaging. They value seamless, secure, and efficient communication, and their needs range from socializing with peers in gaming communities to managing tasks and work-related communications. While the category includes specialized tools for different purposes, users generally seek apps that simplify their communication experience and offer features like privacy, speed, and integration across platforms..",
                'DATING': r"The DATING app category here caters to young adults, primarily those looking for fun, love,lover,a relationship,flirtatious, and sometimes adult-themed interactions. These users value seamless communication, playful emojis, and interactive experiences such as live streaming and casual games. The primary demographic is tech-savvy, looking for apps that allow them to engage in lighthearted, intimate conversations and social interactions without interruptions or privacy concerns. They enjoy playful communication, adult content, and real-time engagement through games or live streaming. The apps in this category target users seeking entertainment, casual dating, and social fun in a more informal and engaging digital environment.",
                "EDUCATION": r"The EDUCATION app category is aimed at self-motivated learners who are looking to acquire new knowledge and skills across a variety of fields, including programming, language learning, online academic courses, and inspiration from thought leaders. These users are typically tech-savvy, enjoy interactive learning experiences, and seek flexible, on-demand access to educational resources. The target audience is broad, ranging from students",
                'ENTERTAINMENT': r"The ENTERTAINMENT app category is tailored to users who are passionate about consuming a wide variety of video content, including movies, TV shows, live events, and exclusive programming. These users enjoy the flexibility of on-demand streaming and value premium, exclusive content from services like Netflix, HBO, Showtime, and Telemundo. The target audience spans across different age groups, with a particular focus on adults who are willing to invest in subscriptions to access high-quality entertainment. The apps in this category cater to users seeking",
                'EVENTS': r"The EVENTS app category targets users who are interested in discovering, attending, and engaging with live events in various forms—whether that's concerts, fitness challenges, cultural festivals, or social gatherings. The ideal user is someone who enjoys exploring local or regional experiences, often on short notice, and values seamless access to ticket purchasing and event details. Users may also be motivated by their interests in fitness, socializing, or cultural events, and they seek platforms that provide personalized event recommendations, ticketing convenience, and social engagement opportunities.",
                'FINANCE': r"In conclusion, the FINANCE app category caters to a broad spectrum of users, from those seeking basic banking solutions to those interested in luxury or status-enhancing financial tools. The common thread across these users is a preference for secure, user-friendly apps that integrate seamlessly into their daily lives..",
                'FOOD_AND_DRINK': r"In conclusion, the FOOD AND DRINK app category serves individuals who are passionate about food, whether through cooking, dining out, or discovering new meal ideas. Users value convenience, variety, and the ability to save on food-related purchases.",
                'HOUSE_AND_HOME': r"The target users of apps in the HOUSE AND HOME category are individuals interested in improving and personalizing their living spaces, whether through home decoration, gardening, DIY projects, or home buying and selling. These users are likely focused on home aesthetics, budget-friendly solutions, and practical home improvement ideas.",
                'LIBRARIES_AND_DEMO': r"In conclusion, the LIBRARIES AND DEMO app category serves a diverse group of users, including those seeking knowledge through religious, philosophical, or academic texts, as well as software developers needing technical tools for project management. Additionally, users of reading apps value customization options for a personalized reading experience.",
                'LIFESTYLE': r"In conclusion, the LIFESTYLE app category caters to users who are interested in enriching their everyday lives through travel, creativity, socializing, and entertainment. They are individuals who value personalization, leisure activities, and connecting with others in meaningful ways.",
                'FAMILY': r"Based on the apps listed under the FAMILY category, the target user group is quite varied, consisting of individuals and households with a broad range of entertainment interests and family friendly. These users likely value activities that are both fun and engaging,enjoy time with family members, with a mix of interactive media, gaming, music, and pop culture.",
                'GAME': r"Based on the apps listed under the GAME category, the target users are likely to be individuals who are passionate about gaming, particularly those who enjoy action-packed, competitive, and immersive gaming experiences. These users are primarily engaged in first-person shooters (FPS), strategy games, and multiplayer online games. The profile is likely to attract younger audiences, especially teens and young adults, who are active gamers with a strong interest in gaming communities and competitive play.",
                'MEDICAL': r"Based on the apps listed under the MEDICAL category, the target users are likely individuals who are focused on managing their health, seeking information on medical conditions, or dealing with specific health-related concerns. The apps suggest a user base that may consist of people actively involved in self-care, chronic condition management, and those seeking support, education, or monitoring tools related to health.",
                'SOCIAL': r"Based on the apps listed under the SOCIAL category, the target users are likely to be active social media users who enjoy connecting with others, similar interest,sharing personal interests, and engaging in online communities. These users are generally younger and tend to prefer platforms that allow for easy communication, social interaction, and sharing content related to their hobbies or interests.",
                'SHOPPING': r"Based on the apps listed under the SHOPPING category, the user profile likely includes individuals who are actively engaged in online shopping, looking for deals, and managing gift cards or cashback offers. These users are typically price-conscious, enjoy discovering new products, and seek convenience in their shopping experiences.",
                'PHOTOGRAPHY': r"Based on the apps listed under the PHOTOGRAPHY category, the user profile likely includes individuals who are passionate about photography, photo editing, and enhancing their images through specialized features like focus control, background effects, and camera tools. These users are often seeking ways to improve their photo-taking experience, whether for professional photography or casual, everyday use.",
                'SPORTS': r"Based on the apps listed under the SPORTS category, the user profile is likely to include individuals who are passionate about sports, enjoy following teams or events, and engage with various sports-related content, such as live broadcasts, news, and fan communities. These users are typically active in both following and participating in sports, and they tend to be highly engaged with their favorite teams or athletes.",
                'TRAVEL_AND_LOCAL': r"Based on the apps listed under the TRAVEL AND LOCAL category, the user profile likely includes individuals who are travel enthusiasts, frequent travelers, and people who prioritize convenience and detailed information about destinations, navigation, and travel experiences. These users typically seek to explore new places, find the best routes and accommodations, and enhance their overall travel experience.",
                'TOOLS': r"Based on the apps listed under the TOOLS category, the user profile likely includes individuals who seek efficiency, convenience, and functionality in managing their devices, improving their digital experience, and facilitating daily tasks. These users are typically tech-savvy and look for tools that enhance their productivity, communication, and device performance.",
                'PERSONALIZATION': r"Based on the apps listed under the PERSONALIZATION category, the user profile likely includes individuals who enjoy customizing and personalizing the look and feel of their mobile devices. These users are generally interested in aesthetic customization, focusing on making their devices unique and expressing their personal style through visual themes, icons, and keyboard designs.",
                'PRODUCTIVITY': r"Based on the apps listed under the PRODUCTIVITY category, the user profile likely includes individuals who prioritize efficiency, organization, and digital productivity in both their personal and professional lives. These users are generally focused on improving time management, collaborating effectively, managing files, and ensuring device security, with an emphasis on streamlining tasks and workflows.",
                'PARENTING': r"Based on the apps listed under the PARENTING category, the user profile likely includes parents, caregivers, and families who are focused on the well-being, development, and entertainment of their children. These users are generally interested in tools that help them manage their children's activities, track their growth, provide educational content, and monitor their safety and health.",
                'WEATHER': r"Based on the apps listed under the WEATHER category, the user profile likely includes individuals who are interested in regularly checking and staying updated on weather conditions. These users are likely to prioritize convenience, accurate information, and customization in weather-related apps.",
                'VIDEO_PLAYERS': r"Based on the apps listed under the VIDEO PLAYERS category, the user profile likely consists of individuals who frequently engage with media content through videos and are looking for versatile and high-quality video playback experiences. The users in this category are likely tech-savvy, media-centric, and enjoy customized viewing options.",
                'NEWS_AND_MAGAZINES': r"Global and local news,Based on the apps listed under the NEWS AND MAGAZINES category, the user profile likely consists of individuals who prioritize staying informed, engaged with current events, and are active consumers of both general and specialized news content. They tend to engage with a variety of media sources across multiple platforms to stay up-to-date on global and local topics.",
                'MAPS_AND_NAVIGATION': r"Based on the apps listed under the MAPS AND NAVIGATION category, the user profile likely consists of individuals who are primarily focused on navigation, route planning, and transportation logistics. These users depend on these tools to manage their travel, whether for personal commutes or professional transportation purposes.",
                '1.9': r"Life Made WI-Fi Touchscreen Photo Frame."     
        }

        # processed the column of "cleaned_user_description" with TF - IDF model
        self.vectorizer_categories, self.categories_matrix = self.categories_to_tfidf(self.Android_df)
        
        # record the chat history
        self.chat_log = []

        # List of default responses if no matches are made
        self.default_responses = [
            "Sorry, Maybe I have no function like this.\nYou can ask the question in a different way.\n",
            "Sorry, seems I can not do that.\nTry to use other ask texts.\n"
        ]
        
        # collect user feedback on this chatbot
        self.user_reviews_to_chatbot ={
            "Rating" : None,
            "Feedback": None,
            "Time": None,
        }

        self.sid = SentimentIntensityAnalyzer()
        self.Android_data_clean()
        self.Apple_data_clean()
        # self.corr_matrix = self.Android_df.corr()
        # self.corr_matrix.to_csv('correlation_matrix.csv')
      
    # Code from "https://www.kaggle.com/code/lava18/all-that-you-need-to-know-about-the-android-market"
    # The function is used to: 
    #  - Convert all app sizes to MB
    #  - Remove '+' from 'Number of Installs' to make it numeric
    #  - Convert all review text to English language using Google Translator library
    def Android_data_clean(self):

        # - Installs : Remove + and , Convert it to float
        self.Android_df['Installs'] = self.Android_df['Installs'].apply(lambda x: x.replace('+', '') if '+' in str(x) else x)
        self.Android_df['Installs'] = self.Android_df['Installs'].apply(lambda x: x.replace(',', '') if ',' in str(x) else x)
        # self.Android_df['Installs'] = self.Android_df['Installs'].replace({',': '', '+': ''}, regex=True)
        self.Android_df['Installs'] = pd.to_numeric(self.Android_df['Installs'], errors='coerce')
        self.Android_df['Installs'] = self.Android_df['Installs'].apply(lambda x: float(x))
        # self.Android_df['Installs'] = self.Android_df['Installs'].apply(lambda x: int(x))

        # - Size : Remove 'M', Replace 'k' and divide by 10^-3
        self.Android_df['Size'] = self.Android_df['Size'].apply(lambda x: str(x).replace('Varies with device', 'NaN') if 'Varies with device' in str(x) else x)
        self.Android_df['Size'] = self.Android_df['Size'].apply(lambda x: str(x).replace('M', '') if 'M' in str(x) else x)
        self.Android_df['Size'] = self.Android_df['Size'].apply(lambda x: str(x).replace(',', '') if ',' in str(x) else x)
        self.Android_df['Size'] = self.Android_df['Size'].apply(lambda x: str(x).replace('+', '') if '+' in str(x) else x)
        self.Android_df['Size'] = self.Android_df['Size'].apply(lambda x: float(str(x).replace('k', '')) / 1000 if 'k' in str(x) else x)
        self.Android_df['Size'] = self.Android_df['Size'].dropna().apply(lambda x: float(x))

        # - Price: Remove '$', Convert it to float
        self.Android_df['Price'] = self.Android_df['Price'].apply(lambda x: str(x).replace('$', '') if '$' in str(x) else str(x))
        self.Android_df['Price'] = self.Android_df['Price'].apply(self.safe_convert_to_float)

        # - Rating: Convert it to float
        self.Android_df['Rating'] = self.Android_df['Rating'].apply(self.safe_convert_to_float)
        # self.Android_df['Reviews'] = self.Android_df['Reviews'].apply(lambda x: int(x))
   
    def Apple_data_clean(self):
        
        # - size_bytes: process with the 'NaN' and convert the size to MB
        self.Apple_df['size_bytes'] = self.Apple_df['size_bytes'].dropna()
        # self.Apple_df['size_bytes'] = self.Apple_df['size_bytes'].apply(lambda x: round(x / (1024 * 1024), 2))
    
    # Convert the cleaned values to float, while handling possible errors
    def safe_convert_to_float(self,x):
        try:
            return float(x) if x else float('nan')  # Ensure empty strings become NaN
        except :
            return float('nan')  # Return NaN for invalid values
    
    # Change the display model of text in the terminal
    def delay_display(self,text):
        delay = [0.03,0.1]  
        weights = [5,1]
        for char in text:
            if char ==' ':
                print(char, end='', flush=True)
                time.sleep(random.choices(delay,weights=weights,k=1)[0])
            else:
                print(char, end='', flush=True)  
                time.sleep(delay[0])
        if len(text) >= 30:
            time.sleep(0.2)
        elif len(text) >= 70:
            time.sleep(0.6)
        
        # record chatbot's response
        self.chat_log.append(f"Chatbot:{text}")
    
    # Use TF-IDF model to process the app description for ios app
    def app_desc_to_tfidf(self, df):
        vectorizer = TfidfVectorizer(stop_words='english')
        app_desc_matrix = vectorizer.fit_transform(df['cleaned_app_desc'])
        return vectorizer, app_desc_matrix
    
    # Use TF-IDF model to process the user description for Andriod app
    def categories_to_tfidf(self,df):
        df["cleaned_user_description"] = df["cleaned_user_description"].fillna("")
        vectorizer = TfidfVectorizer(stop_words='english')
        app_categories_matrix = vectorizer.fit_transform(df["cleaned_user_description"])
        return vectorizer, app_categories_matrix
    
    def stem_words(self,text):
     
    # 2. Remove non-letters 
        letters_only = re.sub("[^\w\s]", " ", text) 
    
    # 3. Convert to lowercase and tokenize into words
        words = word_tokenize(letters_only.lower())  
    # 4. Remove stop words
        stops = set(stopwords.words("english"))
        meaningful_words = [w for w in words if not w in stops]
    
    # 5. Stem words 
        stemmed_words = [self.stemmer.stem(w) for w in meaningful_words]

    # 6. Join the words back into one string separated by space, and return the result
        return " ".join(stemmed_words)
    
    # recommend the proper ios app based on the app description
    def find_nearest_desc(self):
        hint_text = "Please give me the description of app:\n"
        self.delay_display(hint_text)
        user_input = input()
        input_query = self.process_input(user_input)
        input_vec = self.vectorizer.transform([input_query])
        # cacluate the cosine similarity
        similarities = cosine_similarity(input_vec, self.app_desc_matrix).flatten()
        # find the index of most similarities app description
        nearest_index = similarities.argmax()
        
        # get the name and description by index
        app_name = self.Apple_des_df.iloc[nearest_index][self.Apple_des_column_names[1]]
        app_desc = self.Apple_des_df.iloc[nearest_index][self.Apple_des_column_names[3]]
        
        return input_query,app_name,app_desc
    
    # recommend the proper Android app category and Android app in this category based on the the description of user group
    def find_nearest_categories(self,input_query):

        Android_label_list = self.Android_df.columns.to_list()
        input_vec = self.vectorizer_categories.transform([input_query])
        # cacluate the cosine similarity
        similarities = cosine_similarity(input_vec, self.categories_matrix).flatten()
        # find the index of most similarities app description
        nearest_index = similarities.argmax()
        
        # get the name and category by index
        app_name = self.Android_df.iloc[nearest_index][Android_label_list[0]]
        app_category = self.Android_df.iloc[nearest_index][Android_label_list[1]]
        
        return app_name,app_category

    def analyze_sentiment(self,user_review):
        sentiment_scores = self.sid.polarity_scores(user_review)
        compound_scores = sentiment_scores['compound']
        return compound_scores
        # avg_compound_scores = compound_scores.mean()
        # print(f"This {app_name} is {avg_compound_scores}")

    # extract keywords by KeyBERT Model 
    def extract_keywords(self,text,top_n=5):
        if isinstance(text, float):
            text = str(text)
    
        keywords = self.kw_model.extract_keywords(text, top_n=top_n)
        return [kw[0] for kw in keywords]  
    
    # check if chatbot's responses fit the user's need
    def check_answer(self):
        text = 'Does this answer fit your requirements? ( yes / no )\n'
        self.delay_display(text)
        while True:
            user_input = input()
            processed_input = self.process_input(user_input)
            
            if re.search(r'\b'+ 'yes' + r'\b',processed_input):
                return True
            elif re.search(r'\b'+ 'no' + r'\b',processed_input):
                return False
            else:
                print("I can not understand,please tell me 'yes' or 'no'")
                
    def collect_user_feedback(self):
        
        text1 = "Thank you for experiencing this chatbot, Please rate this chatbot (1.0 - 5.0) :\n"
        self.delay_display(text1)
        user_input1 = input()
        processed_input1 = self.process_input(user_input1)
        # append the user rating to dictionary
        self.user_reviews_to_chatbot["Rating"] = processed_input1
        text2 = "Lastly, Please give your feedback on this chatbot:\n"
        self.delay_display(text2)
        user_input2 = input()
        processed_input2 = self.process_input(user_input2)
        # append the user feedback to dictionary
        self.user_reviews_to_chatbot["Feedback"] = processed_input2
        
        # get the current time 
        self.current_time = datetime.now().strftime("%Y_%m_%d-%I_%M_%S_%p")
        self.user_reviews_to_chatbot['Time'] = self.current_time
        
        # Save the user_reviews dictionary to json file
        os.makedirs('user_feedback/', exist_ok=True)
        json_object = json.dumps(self.user_reviews_to_chatbot, indent=4)
        with open(f'user_feedback/{self.current_time}.json', "w") as outfile:
            outfile.write(json_object)
        
        end_text = "Thank you for your patience, may this experience bring growth to us both!\n"
        self.delay_display(end_text)
                
    # remind the users that the function they experienced has ended
    def user_reminder(self,content):
        reminder_text = f"You have tried the function of {content}, you can continue or try some other functions.\n"
        self.delay_display(reminder_text)

    def greeting(self):
        self.delay_display(f"Hello I am {self.name}, I'am here to help you develop or improve your app by providing and analyzing app data.\n")

    def farewell(self):
        self.conversation_is_active = False
        responses = ['Goodbye',
                    'Have a nice day',
                                     ]           
        # when user want to quit the chatbot, collect the feedback and save it to chatlog_history
        self.collect_user_feedback()
        self.save_chatlog_history()
        self.delay_display(random.choice(responses))
        return None
    
    # check if the user want to experience the guidence
    def user_guidence(self):
        while True:
            user_input = self.receive_input()
            processed_input = self.process_input(user_input)
        
            if processed_input == "yes":
                
                # User Consent for Guidelines 
                accept_text = 'Thank you for your trust, the guidence will begin.'
                self.delay_display(accept_text)
                return True
            
            elif processed_input == "no":
                
                # User reject Guidelines 
                reject_text = "Okay, You can always check the instructions by entering 'Instruction', which I highly recommend for new users.\n"
                self.delay_display(reject_text)
                return False
            
            else:
                self.delay_display("Please input 'yes' or 'no'.\n")
    
    # In User guidence: check which kind pf app data user want to know
    def determine_Android_or_Ios(self):
        platform_text = "Which kind of app do you want to check or have developed? ('Android' / 'ios') \n"
        self.delay_display(platform_text)
        while True:
            user_input = self.receive_input()
            processed_input = self.process_input(user_input)
            if processed_input == 'android':
                return True
            elif processed_input == 'ios': 
                return False
            else:
                text = "I can not understand, please print 'Android' or 'ios'.\n"
                self.delay_display(text)

    # In User guidence: check the develop expeience of the user   
    def determine_beginner_or_experienced(self):
        
        introduce_text = 'In order to better help you develop your app, please let us know your experience in app development:\n'
        choice_text = "1. new developer \n2. experienced developer ( Developed one or more apps that are already in app store )\n"
        self.delay_display(introduce_text)
        self.delay_display(choice_text)
        
        while True:
            user_input = self.receive_input()
            processed_input = self.process_input(user_input)
            if processed_input == '1':
                return True
            elif processed_input == '2':
                return False
            else:
                text = "I can not understand, please print '1' or '2'\n"
                self.delay_display(text)
    
    # recommend the android app category based on the target user group described by the developer
    # For the function is both used in the stage of 'user_guidence' and the stage of user search freely
    # So, I set the boolean value of 'guidence_use' to control the function display different content in differnet stages
    def target_user_Android(self,guidence_use = True):
        # In the stage of user_guidence, If the user is an new android developer, the function start
        if guidence_use:
            text1 = 'The first step in developing an app is to identify your target users \n'
            text2 = "I'll categorise the app you envisage based on your description of the user group.\n"
            self.delay_display(text1)
            self.delay_display(text2)

        text3 = 'Please briefly describe your target users:\n'
        self.delay_display(text3)
        user_input = input()
        processed_input = self.process_input(user_input)
        app_name,app_categories = self.find_nearest_categories(processed_input)
        
        # The guidence will continue by analyzing the size / price / installs information of android apps in app_categories
        if guidence_use:
            self.Android_category_information(app_categories)
            time.sleep(2)
            print("\n\n")
            self.Android_size_information(app_categories)
            time.sleep(2)
            print("\n\n")
            self.Android_price_information(app_categories)
            time.sleep(2)
            print("\n\n")
    
            self.Android_installs_information(app_categories)
            time.sleep(2)
            print("\n\n")            

            self.Android_rating_information(app_categories)
            time.sleep(2)
            print("\n\n")            

            end_text = f"Congratulations on completing the guide. I hope it helps you gain a preliminary understanding of the app market.\n"
            instrut_text = "You can always check the instructions by entering 'Instruction', which I highly recommend for the new users.\n"
            self.delay_display(end_text)
            self.delay_display(instrut_text)
        else:
            self.Android_category_information(app_categories,False)

    def Android_category_information(self,category,guidence_use = True):
        
        # get the user group description of this category
        user_group_des = self.user_group_description_dict_Android.get(category)

        # Caculate the number of app in this category
        the_category_apps = self.Android_df[self.Android_df['Category'] == category]
        the_category_count = the_category_apps.shape[0]

        total_app = len(self.Android_df)
        category_percentage = (the_category_count / total_app) * 100

        keywords_desc = self.extract_keywords(user_group_des)
        
        # When the function is used in the guidline flow
        if guidence_use:
            text_overview = f"According to your description, your app may belong to {category}.\nThe keywords of this category are: {keywords_desc}.\nThere are {the_category_count} apps in this category, which accounts for {category_percentage:.2f} per cent of the total market.\n"
            self.delay_display(text_overview)
            
            loop = True
            while loop:
                Ask_text = "Do you want to check the full description of this category? ( yes or no )\n"
                self.delay_display(Ask_text)
                user_input = input()
                processed_input = self.process_input(user_input)
                if processed_input == "yes":
                    text_description = f"The description of this category is {user_group_des}.\n"
                    self.delay_display(text_description)
                    loop = False
                elif processed_input == "no":
                    loop = False
                else:
                    text = "Sorry I can not understand, please input 'yes' or 'no'.\n"
                    self.delay_display(text)

        else:
            text_overview = f"Start from the category,This app belongs to {category}.\nThe keywords of this category are: {keywords_desc}.\nThere are {the_category_count} apps in this category, which accounts for {category_percentage:.2f} per cent of the total market.\n"
            self.delay_display(text_overview)
            loop = True
            while loop:
                Ask_text = "Do you want to check the full description of this category? ( yes or no )\n"
                self.delay_display(Ask_text)
                user_input = input()
                processed_input = self.process_input(user_input)
                if processed_input == "yes":
                    text_description = f"The description of this category is {user_group_des}.\n"
                    self.delay_display(text_description)
                    loop = False
                elif processed_input == "no":
                    loop = False
                else:
                    text = "Sorry I can not understand, please input 'yes' or 'no'.\n"
                    self.delay_display(text)

        # Analyze and rank according to the number of apps in this category
        category_counts = self.Android_df['Category'].value_counts()
        sorted_category_counts = category_counts.sort_values(ascending=False)

        # get the rank of the category and give suggestion
        rank = sorted_category_counts.index.get_loc(category) + 1
        if guidence_use:
            if rank == 1 or rank == 2:
                text1 = f"The rank according to the number of apps of is {rank}, which means your app may belong to one of the largest categories in the app store,\nYou have accurately observed the mainstream app markets.\n"
                self.delay_display(text1)
            
            elif 2 < rank <= 19:
                text2 = f"The rank according to the number of apps of is {rank},  which means this category still leaves space for you to develop your app.\n" 
                self.delay_display(text2)
            
            else:
                text3 = f"The rank according to the number of apps of is {rank},  which means you have pinpointed a gap in the app market for your app.\n"
                self.delay_display(text3)
        else:
            text1 = f"The rank according to the number of apps of is {rank}.\n"
            self.delay_display(text1)

        # get the top app name in this category by Installs and Content Rating
        Android_sort_Installs_df = self.Android_df.sort_values(by="Installs",ascending=False)
        Android_sort_rating_df = self.Android_df.sort_values(by='Content Rating',ascending=False)
        
        condition_Installs = Android_sort_Installs_df['Category'] == category
        condition_rating = Android_sort_rating_df['Category'] == category
        
        top_Installs_app = Android_sort_Installs_df[condition_Installs]
        top_Installs_app_name = top_Installs_app['App'].iloc[0]

        top_rating_app = Android_sort_rating_df[condition_rating]
        top_rating_app_name = top_rating_app['App'].iloc[0]

        text5 = f"The app with most installs in this category is {top_Installs_app_name}, and the app with highest rating is {top_rating_app_name}\n" 
        self.delay_display(text5)

    # Helping developers understand SIZE situation in the app marketplace of Android
    def Android_size_information(self,category,size = 0.0,guidence_use = True):
        
        if guidence_use:
            intro_text = "Planning a proper size for your app is also a part to consider.\n"
            self.delay_display(intro_text)
            while True:
                ask_text = 'What do you think is the best size for your app (MB)?\n'
                self.delay_display(ask_text)
                user_input_size = input()
                self.chat_log.append(f"User:{user_input_size}")
                try:
                    size = float(user_input_size)
                    break
                except:
                    text = "Please give me a number.\n"
                    self.delay_display(text)
            
        # Analyze the information of size in this category
        the_category_apps = self.Android_df[self.Android_df['Category'] == category]
        the_category_count = the_category_apps.shape[0]
        
        # Find the max, minimun, average size of the apps in this category
        size_max = the_category_apps["Size"].max()
        size_min = the_category_apps["Size"].min()
        size_mean = the_category_apps['Size'].mean()
        condition_max = the_category_apps["Size"] == size_max
        
        # caculate the percentage of number of max size apps in this category
        number_of_size_max = the_category_apps[condition_max].shape[0]
        percentage_max = (number_of_size_max / the_category_count) * 100

        hint_text = f"The max size of app in the category is over {size_max} MB,\nthe minimun size of app is {size_min} MB,\nand the average size is {size_mean:.2f} MB\n"
        self.delay_display(hint_text)
        
        if guidence_use:
            # give the suggestion and analysis 
            if size > size_max:
                text1 = f"This size might be a little big, there are only {percentage_max:.2f}% apps are around {size_max} MB.\nSo, that might not be the proper size for you.\n"
                self.delay_display(text1)
            elif size < size_min:
                text2 = f"This size might be TOO SMALL, I do not think it's a wise choice\n"
                self.delay_display(text2)
            else:
                text3 = f"It can be a proper size for your app.\n"
                self.delay_display(text3)
        else:
            text1 = f"The app's size is {size} MB.\n"
            self.delay_display(text1)
            if size > size_mean:
                text1 = f"It's a relatively heavier size app in this category.\nIn fact, Most top rated apps are optimally sized between ~2MB to ~40MB.\nCheck the rating and installs of this app to see if it fits this conclusion.\n"
                self.delay_display(text1)
            else:
                text2 = f"It's a relatively lighter size app in this category.\nIn fact, Most top rated apps are optimally sized between ~2MB to ~40MB.\nAnd Users also tend to prefer apps that are smaller in size.\n"
                self.delay_display(text2)

    # Helping developers understand price situation and strategy in the app marketplace of Android   
    def Android_price_information(self,category,price = 0.0,guidence_use = True):
        
        intro_text = "A reasonable price strategy affects app ratings and downloads.\nWhile free apps dominate the market, paid apps still have many advantages of their own.\n"
        self.delay_display(intro_text)
        if guidence_use:
            while True:
                ask_text = 'What is your price prediction for your app ? ( If Free, input 0 )\n'
                self.delay_display(ask_text)
                user_input_price = input()
                self.chat_log.append(f"User:{user_input_price}")
                try:
                    price = float(user_input_price)
                    break
                except:
                    text = "Please give me a number.\n"
                    self.delay_display(text)
                    
        # Analyze the information of price in this category
        the_category_apps = self.Android_df[self.Android_df['Category'] == category]
        the_category_count = the_category_apps.shape[0]
        
        # find the max, minimun, average size of the apps in this category
        price_max = the_category_apps["Price"].max()
        price_min = the_category_apps["Price"].min()
        price_mean = the_category_apps['Price'].mean()
        
        condition_min = the_category_apps["Price"] == price_min
        
        # caculate the percentage of number of free apps and paid apps in this category
        number_of_free = the_category_apps[condition_min].shape[0]
        percentage_free = (number_of_free / the_category_count) * 100
        percentage_paid = 100 - percentage_free

        hint_text = f"The max price of app in the category is {price_max} dollar, and the average price is {price_mean:.2f} dollar\n"
        self.delay_display(hint_text)
        if guidence_use:
            # give the suggestion and analysis 
            if price > price_max:
                text1 = f"This price might be a little expensive, which may affect the user's desire to download\n"
                self.delay_display(text1)
            elif price == price_min:
                text2 = f"Your price choice is in line with the market mainstream, {percentage_free:.2f}% app are free in this category.\nMeanwhile you need to think and create the profitability of the app like Advertised, paid version,subscription-based and Inside purchase options\n"
                self.delay_display(text2)
            else:
                text3 = f"That's also a good choice,{percentage_paid:.2f}% app are paid in this category.\nMeanwhile you need to consider:\nimprove the professionalism of the app for example advanced features to attract users\n"
                self.delay_display(text3)
        else:
            text1 = f"The app's price is {price} dollar.\n"
            self.delay_display(text1)
            if price == price_min:
                text2 = f"The app's price choice is in line with the market mainstream, {percentage_free:.2f}% app are free in this category.\nIn fact,compared to paid apps, free apps generally have an advantage in terms of Installs and ratings.\n"
                self.delay_display(text2)
            else:
                text3 = f"Seems the app is a paid app, It's also a good choice,{percentage_paid:.2f}% app are paid in this category.\nIf you also want to make a paid app, you need to consider:\nImprove the professionalism of the app for example advanced features to attract users\n"
                self.delay_display(text3)
    
    # Helping developers understand install situation and strategy in the app marketplace of Android   
    def Android_installs_information(self,category,installs =0.0,guidence_use = True):
        if guidence_use:
            intro_text = "Next,predicting app's installs is also an important step in app developing.\nIntuitively, app Installs correlate with your app's profitability\nCarefully estimate your app download volume to ensure your budget yields a return.\n"
            self.delay_display(intro_text)
            while True:
                ask_text = "Predict your app's installs ?\n"
                self.delay_display(ask_text)
                user_input_installs = input()
                self.chat_log.append(f"User:{user_input_installs}")
                try:
                    installs = float(user_input_installs)
                    break
                except:
                    text = "Please give me a number.\n"
                    self.delay_display(text)
        else:
            intro_text = "Next, Analysing app's installs is also an important step in app developing.\nIntuitively, app Installs correlate with the app's profitability\nFor an app developer,carefully analyze and estimate his app download volume to ensure the budget yields a return.\n"
            self.delay_display(intro_text)

        # Analyze the information of size in this category
        the_category_apps = self.Android_df[self.Android_df['Category'] == category]
        the_category_count = the_category_apps.shape[0]
        
        # Find the max, minimun, average size of the apps in this category
        installs_max = the_category_apps["Installs"].max()
        installs_min = the_category_apps["Installs"].min()
        installs_mean = the_category_apps['Installs'].mean()
        condition_max = the_category_apps["Installs"] == installs_max

        number_of_installs_max = the_category_apps[condition_max].shape[0]
        percentage_max = (number_of_installs_max / the_category_count) * 100

        hint_text = f"The max installs of app in the category is over {installs_max} ,\nthe minimun installs of app is {installs_min} ,\nand the average installs is {installs_mean:.2f} \n"
        self.delay_display(hint_text)
        # give the suggestion and analysis 
        if guidence_use:
            if installs > installs_max:
                text1 = f"This installs you predict is bigger than the max installs,I'm glad to see your ambition.\nHowever,think carefully about how to realize that.\n"
                self.delay_display(text1)
            elif installs < installs_min:
                text2 = f"This installs you predict might be TOO SMALL, It may represent that your app is not competitive enough\n"
                self.delay_display(text2)
            else :
                text3 = f"It can be a proper prediction of installs for your app.\nThis proves once again that you have a clear understanding of the current state of the app market.\n"
                self.delay_display(text3)
        else:
            text1 = f"The app's installs is {installs}.\n"
            self.delay_display(text1)
            if installs > installs_mean:
                text2 = f"The app performs well in terms of Installs compared to similar products.\nAnd maybe you can find the reason by focusing on and analyzing its ratings and size.\n"
                self.delay_display(text2)
            else:
                text3 = f"\nThe app performs relatively not well in terms of Installs compared to similar products.\nAnd maybe you can find the reason by focusing on and analyzing its ratings and size.\n"
                self.delay_display(text3)
    
    # Helping developers understand install situation and strategy in the app marketplace of Android   
    def Android_rating_information(self,category,ratings = 0.0,guidence_use = True):
        intro_text = "The last thing you may need to focus on is the rating.\n"
        self.delay_display(intro_text)
        
        # Analyze the information of size in this category
        the_category_apps = self.Android_df[self.Android_df['Category'] == category]
        
        # find the max, minimun, average size of the apps in this category
        ratings_max = the_category_apps["Rating"].max()
        ratings_min = the_category_apps["Rating"].min()
        ratings_mean = the_category_apps['Rating'].mean()
        hint_text = f"The max rating of app in the category is {ratings_max} ,\nthe minimun rating of app is {ratings_min},\nand the average rating is {ratings_mean:.1f} \n"
        self.delay_display(hint_text)
        if guidence_use:
            text = "Set a target and Try to win over users with your app!\n"
            self.delay_display(text)
        else:
            # give the suggestion and analysis 
            text1 = f"The app's rating is {ratings}.\n"
            self.delay_display(text1)
            if ratings > ratings_mean:
                text2 = f"The app performs well in terms of ratings compared to similar products.\nThere are many factors that influence an app's rating,\nbut I highly recommend you check and collect user reviews for analysis.\n"
                self.delay_display(text2)
            else:
                text3 = f"The app performs relatively not well in terms of ratings compared to similar products.\nThere are many factors that influence an app's rating,\nbut I highly recommend you check and collect user reviews for analysis.\n"
                self.delay_display(text3)
   
    # the guidence for experienced android developer
    def Android_experienced_developer(self):
        introduce_text = "For developers with existing apps, I will analyze your app based on current data and provide some suggestions.\n"
        self.delay_display(introduce_text)
        self.delay_display("Please tell me the name of the app you have developed:\n")
        user_input = input()
        processed_input = self.process_input(user_input)
        # First, find and analyze the android app developed from the user
        app_name = self.search_Android_app(processed_input)
        app_information_dict = self.search_Android_app_information(app_name)
        time.sleep(2)
        print("\n\n") 
        # conduct competitive analysis for the app
        self.Android_app_competitive_analysis(app_name,app_information_dict,True)
        time.sleep(2)
        print("\n\n")
        # check and analyze the user reviews of the app
        self.Android_app_review_sentiment(app_name,guidline_use=True)
        time.sleep(2)
        print("\n\n") 
        end_guidence_response = 'Now the guidence end, you can free to use the chatbot.\n'
        self.delay_display(end_guidence_response)
        instrut_text = "You can always check the instructions by entering 'Instruction', which I highly recommend for the new users.\n"
        self.delay_display(instrut_text)

    def Android_app_competitive_analysis(self,app_name,app_information_dict,guidline_use = False):
        if guidline_use:
            intro_text = "Thank you, I have understood the current status of your app.\nI will do my best to provide suggestions for improving your app.\n"
            self.delay_display(intro_text)
        text = "Among apps in the same categories, the performance of your app is as follows:\n"
        self.delay_display(text)

        # Get the information of category of the app 
        category = app_information_dict["category"]
        the_category_apps = self.Android_df[self.Android_df['Category'] == category]
        the_category_count = the_category_apps.shape[0]
        the_category_apps_copy = the_category_apps.copy()
        # rank the app based on several data types
        the_category_apps_copy["Install_Rank"] = the_category_apps_copy["Installs"].rank()
        the_category_apps_copy["Rate_Rank"] = the_category_apps_copy["Rating"].rank()
        the_category_apps_copy["Size_Rank"] = the_category_apps_copy["Size"].rank()
        the_category_apps_copy["Price_Rank"] = the_category_apps_copy["Price"].rank()
 
        # get app's rank by installs 
        rank_Installs = the_category_apps_copy[the_category_apps_copy['App'] == app_name]["Install_Rank"].values[0]
        rank_Installs_percentage = (rank_Installs / the_category_count) * 100
        
        rank_rating = the_category_apps_copy[the_category_apps_copy['App'] == app_name]["Rate_Rank"].values[0]
        rank_rating_percentage = (rank_rating / the_category_count) * 100

        rank_size = the_category_apps_copy[the_category_apps_copy['App'] == app_name]["Size_Rank"].values[0]
        rank_size_percentage = (rank_size / the_category_count) * 100

        rank_price =the_category_apps_copy[the_category_apps_copy['App'] == app_name]["Price_Rank"].values[0]
        rank_price_percentage = (rank_price / the_category_count) * 100
        
        # display the rank of the app in Installs,rating,size,and price
        result_text1 = f'Install Rank is {rank_Installs}, Install percentage rank is first {rank_Installs_percentage:.2f}%.\n'
        result_text2 = f'Rating Rank is {rank_rating}, Rating percentage rank is first {rank_rating_percentage:.2f}%.\n'
        result_text3 = f'size Rank is {rank_size}, size percentage rank is first {rank_size_percentage:.2f}%.\n'
        result_text4 = f'price Rank is {rank_price}, price percentage rank is first {rank_price_percentage:.2f}%.\n'
        
        self.delay_display(result_text1)
        self.delay_display(result_text2)
        self.delay_display(result_text3)
        self.delay_display(result_text4)
        time.sleep(2)
        print("\n\n")
        
        
        # Give suggestion based on rank
        if rank_Installs_percentage > 40:
            Install_advice = "I noticed that App Installs don't have a big competitive advantage.\nFor that the correlation between Installs and reviews is 0.63,\nYou should pay more attention to collect and analyze the content of reviews of your app.\n"
            self.delay_display(Install_advice)
        else:
            Install_advice = "I noticed that App Installs have a good competitive advantage.\nStill, for that the correlation between Installs and reviews is 0.63,\nYou should pay attention to collect and analyze the content of reviews of your app.\n"
            self.delay_display(Install_advice)
            time.sleep(2)
            print("\n\n")

        if rank_rating_percentage > 40:
            rate_advice = "I noticed that App rate seems a bit lower than other apps.\nYou should pay more attention to collect and analyze the content of reviews of your app.\nMeanwhile,adjusting the size and payment policy may also help improve your rating.\n"
            self.delay_display(rate_advice)
            time.sleep(2)
            print("\n\n")

        else:
            rate_advice = "I noticed that App rate have a good competitive advantage.\nStill,you should pay more attention to collect and analyze the content of reviews of your app.\nMeanwhile,adjusting the size and payment policy may also help improve your rating.\n"
            self.delay_display(rate_advice)
            time.sleep(2)
            print("\n\n")

        # This size strategy comes from: https://www.kaggle.com/code/lava18/all-that-you-need-to-know-about-the-android-market/notebook
        if  2 <= app_information_dict["size"] <=40:
            size_advice = "You app has a proper size,\nMost top rated apps are optimally sized between ~2MB to ~40MB - neither too light nor too heavy.\n"
            self.delay_display(size_advice)
            time.sleep(2)
            print("\n\n")

        elif app_information_dict["size"] > 40:
            size_advice = "You app seems have a heavy size, which may influence the performance of your app.\nMost top rated apps are optimally sized between ~2MB to ~40MB - neither too light nor too heavy.\n"
            self.delay_display(size_advice)
            time.sleep(2)
            print("\n\n")

        else:
            size_advice = "You app seems have a light size, which may influence the performance of your app.\nMost top rated apps are optimally sized between ~2MB to ~40MB - neither too light nor too heavy.\n"
            self.delay_display(size_advice)
            time.sleep(2)
            print("\n\n")

        if app_information_dict["price"] == 0:
            price_advice = "Your price choice is in line with the market mainstream, most apps are free in the market.\nMeanwhile you need to think and create the profitability of the app like Advertised, paid version,subscription-based and Inside purchase options.\n"
            self.delay_display(price_advice)

        elif 1 <= app_information_dict["price"] <=30:
            price_advice = "Your price choice is proper.\nMeanwhile you need to consider:\nImprove the professionalism of the app for example advanced features to attract users.\n"
            self.delay_display(price_advice)

        else:
            price_advice = "Your price choice maybe not wise enough.\nMost top rated apps are optimally priced between ~1\$ to ~30\$. There are only a very few apps priced above 20\$.\n"
            self.delay_display(price_advice)

    # Give user an overview of android app market 
    def overview_Android_market(self):
        # print('overview_Android is run')
        Android_label_str = ', '.join(self.Android_label_list)
        # Display the list of data kinds for user's to choose
        hint_text = f"The features of Android app market are:\n{Android_label_str}.\n"
        self.delay_display(hint_text)
        
        loop = True
        while loop:
            count = 0
            ask_text = 'Which kind of data do you want check?\n'
            self.delay_display(ask_text)
            user_input = input()
            processed_input = self.process_input(user_input)
            if processed_input in self.Android_label_list:
                processed_input = processed_input.title()
                self.overview_of_apps = self.Android_df[processed_input].value_counts().sort_values(ascending=False)

                labels = self.overview_of_apps.index
                value = self.overview_of_apps.values

                for i,j in zip(labels,value):
                    if isinstance(i,str):
                        i = i.title()
                        i = i.replace('_',' ')
                    # offer an overview of the data user choose like category or size
                    response = f'The {processed_input} kind is {i}, and it has {j} apps.\n'
                    self.delay_display(response)
                    loop = False
                    count += 1
                    if count >= 10:
                        time.sleep(2)
                        print("\n\n")
                        self.delay_display("For the consideration of time, I only display part of the data.\nStill, you can see the trend of the whole app market.\n")
                        break
            else:
                text = "Please tell me the kind of data. (Check the data feature list above)\n"
                self.delay_display(text)
            
    # Give user an overview of apple app market 
    def overview_Apple_market(self):
        # print('overview_Apple is run')
        Apple_label_str = ', '.join(self.Apple_label_list)
        hint_text = f"The features of IOS app market are:\n{Apple_label_str}.\n"
        self.delay_display(hint_text)

        loop = True
        while loop:
            count = 0
            ask_text = 'Which kind of data do you want check?\n'
            self.delay_display(ask_text)
            processed_input = input()
            self.chat_log.append(f"User:{processed_input}")
            if processed_input in self.Apple_label_list:

                self.overview_of_apps = self.Apple_df[processed_input].value_counts().sort_values(ascending=False)

                labels = self.overview_of_apps.index
                value = self.overview_of_apps.values

                for i,j in zip(labels,value):
                    if isinstance(i,str):
                        i = i.title()
                        i = i.replace('_',' ')
                    response = f'The {processed_input} kind is {i}, and it has {j} apps.\n'
                    self.delay_display(response)
                    loop = False
                    count += 1
                    if count >= 10:
                        time.sleep(2)
                        print("\n\n")
                        self.delay_display("For the consideration of time, I only display part of the data.\nStill, you can see the trend of the whole app market.\n")
                        break
            else:
                text = "Please tell me the kind of data. (Check the data feature list above)\n"
                self.delay_display(text)
    
    # search android app by app name
    def search_Android_app(self,processed_input): 
        
        # Seperate user's input by ' ' 
        answer_fit = True
        while answer_fit:
            keywords = processed_input.split()
            pattern = ".*" + ".*".join(keywords) + ".*"
            # offer a list contains all the android app names which similar with user's input
            matched_apps = self.Android_df[self.Android_df['App'].str.contains(pattern, case=False, na=False)]
            # matched_apps = [app for app in self.Android_app_name_list if re.search(pattern, app, re.IGNORECASE)]
            
            # if the matched app remain
            if not matched_apps.empty:
                self.delay_display("Matched App List:\n")
                matched_apps_str = ', '.join(matched_apps["App"].astype(str))
                self.delay_display(matched_apps_str)
                
                ask_text = "\nDoes the list include the app you need?\nIf yes, please enter the app's name. If no, please enter 'no'.\n"  
                self.delay_display(ask_text)
                app_choice = input()
                self.chat_log.append(f"User:{app_choice}")
                if app_choice in matched_apps["App"].values:
                    return app_choice
                
                # check if the user want to continue searching 
                elif app_choice.lower() == "no":
                    text ="I am sorry, maybe there is no app you search for.\n"
                    self.delay_display(text)
                    text1 = "You can input the 'App_Name' again or input 'no' to quit.\n"
                    self.delay_display(text1)
                    user_input = input()
                    processed_input = self.process_input(user_input)
                    if processed_input == 'no':
                        sorry_text = "I'am sorry that I did not help you.\n"
                        self.delay_display(sorry_text)
                        return False
            else:
                sorry_text = "I am sorry, maybe there is no app you search for.\n"
                self.delay_display(sorry_text)
                text1 = "You can input the 'App_Name' again or input 'no' to quit.\n"
                self.delay_display(text1)
                user_input = input()
                self.chat_log.append(f"User:{user_input}")
                processed_input = self.process_input(user_input)
                if processed_input == 'no':
                    sorry_text = "I'am sorry that I did not help you.\n"
                    self.delay_display(sorry_text)
                    return False
    
    # search ios app by app name
    def search_Apple_app(self,processed_input): 
        
        # Seperate user's input by ' ' 
        answer_fit = True
        while answer_fit:
            keywords = processed_input.split()
            pattern = ".*" + ".*".join(keywords) + ".*"
            matched_apps = self.Apple_df[self.Apple_df['track_name'].str.contains(pattern, case=False, na=False)]
            # matched_apps = [app for app in self.Android_app_name_list if re.search(pattern, app, re.IGNORECASE)]
            
            if not matched_apps.empty:
                self.delay_display("Matched App List:\n")
                matched_apps_str = ', '.join(matched_apps["track_name"].astype(str))
                self.delay_display(matched_apps_str)
                
                ask_text = "\nDoes the list include the app you need?\nIf yes, please enter the app's name. If no, please enter 'no'.\n"  
                self.delay_display(ask_text)
                app_choice = input()
                self.chat_log.append(f"User:{app_choice}")
                if app_choice in matched_apps["track_name"].values:
                    return app_choice
                
                elif app_choice.lower() == "no":
                    text ="I am sorry, maybe there is no app you search for.\n"
                    self.delay_display(text)
                    text1 = "You can input the 'App_Name' again or input 'no' to quit.\n"
                    self.delay_display(text1)
                    user_input = input()
                    processed_input = self.process_input(user_input)
                    if processed_input == 'no':
                        sorry_text = "I'am sorry that I did not help you.\n"
                        self.delay_display(sorry_text)
                        return False
            else:
                sorry_text = "I am sorry, maybe there is no app you search for.\n"
                self.delay_display(sorry_text)
                text1 = "You can input the 'App_Name' again or input 'no' to quit.\n"
                self.delay_display(text1)
                user_input = input()
                processed_input = self.process_input(user_input)
                if processed_input == 'no':
                    sorry_text = "I'am sorry that I did not help you.\n"
                    self.delay_display(sorry_text)
                    return False
    
    # offer detailed information of the android app that user searched                   
    def search_Android_app_information(self,app_name):
        app_information_dict = { 
        }
        # print('search_Android_app_information run')
        # App_feature_str = ', '.join(self.Android_label_list)
        
        # get all kinds of information from dataset
        for i in self.Android_label_list:
            condition = self.Android_df['App'] == app_name
            target_df = self.Android_df[condition]
            result = target_df[i.title()].iloc[0]
            if isinstance(result, np.float64):
                result = float(result)  # Transfrom to python's float
            elif isinstance(result, np.int64):
                result = int(result)   # Transfrom to python's int
            app_information_dict[i] = result
        # print(app_information_dict)
       
        app_information_text = f"The app's category is {app_information_dict['category']},\nThe app's rating is {app_information_dict['rating']},\nThe app's size is {app_information_dict['size']} MB,\nThe app's installs is {app_information_dict['installs']},\nThe app's price is {app_information_dict['price']} dollar.\n"
        self.delay_display(app_information_text)
        Ask_text = 'Would you like to view all the information about this app?\n'
        self.delay_display(Ask_text)
        
        loop = True
        while loop:
            user_input = input()
            processed_input = self.process_input(user_input)
            if processed_input == 'yes':
                dict_str = str(app_information_dict)
                dict_information = f"All information of this app is as follows:\n{dict_str}.\n"
                self.delay_display(dict_information)
                text2 = f'My advice for you is to focus on evaluating four key metrics: Rating, Size, Installs, Price.\n'
                self.delay_display(text2)
                loop = False
            elif processed_input == 'no':
                text2 = f'Okay.Among these information, My advice for you is to focus on evaluating four key metrics: Rating, Size, Installs, Price.\n'
                self.delay_display(text2)
                loop = False
            else:
                self.delay_display("I'am sorry, I can not understand,please tell me yes or no.\n")
        return app_information_dict
    
    # offer detailed information of the ios app that user searched     
    def search_Apple_app_information(self,app_name):
        app_information_dict = { 
        }
        # print('search_Android_app_information run')
        # App_feature_str = ', '.join(self.Android_label_list)

        for i in self.Apple_label_list:
            condition = self.Apple_df['track_name'] == app_name
            target_df = self.Apple_df[condition]
            result = target_df[i].iloc[0]
            if isinstance(result, np.float64):
                result = float(result)  # Transfrom to python's float
            elif isinstance(result, np.int64):
                result = int(result)   # Transfrom to python's int
            app_information_dict[i] = result
        # print(app_information_dict)
       
        app_information_text = f"The app's category is {app_information_dict['prime_genre']},\nThe app's rating is {app_information_dict['user_rating']},\nThe app's size is {app_information_dict['size_bytes']} MB,\nThe app's price is {app_information_dict['price']} dollar.\n"
        self.delay_display(app_information_text)
        Ask_text = 'Would you like to view all the information about this app?\n'
        self.delay_display(Ask_text)
        
        loop = True
        while loop:
            user_input = input()
            processed_input = self.process_input(user_input)
            if processed_input == 'yes':
                dict_str = str(app_information_dict)
                dict_information = f"All information of this app is as follows:\n{dict_str}.\n"
                self.delay_display(dict_information)
                text2 = f'My advice for you is to focus on evaluating four key metrics: prime genre, user rating, size bytes, price.\n'
                self.delay_display(text2)
                loop = False
            elif processed_input == 'no':
                text2 = f'My advice for you is to focus on evaluating four key metrics: prime genre, user rating, size bytes, price.\n'
                self.delay_display(text2)
                loop = False
            else:
                self.delay_display("I'am sorry, I can not understand,please tell me yes or no.\n")

        
        return app_information_dict

    # search android app by filters
    # if user do not want to use this filter for searching
    # 'run' = False, and return a different condition   
    def Android_get_category_filter(self, run = True):
        text = "Okay, Let's start searching by filters.\n"
        self.delay_display(text)
        if run:
            while True:
                Android_categories = self.Android_df["Category"].unique().tolist()
                Android_categories_str = ', '.join(Android_categories)
                text = f"The category list is : {Android_categories_str}.\n"
                self.delay_display(text)
                self.delay_display("Please tell me the category of the app you searched or input 'skip'.\n")
                category_input = input()
                self.chat_log.append(f"User:{category_input}")
                for i in Android_categories:
                    if category_input == i :
                        category_condition = self.Android_df["Category"] == i
                        return category_condition
                    elif category_input == 'skip':
                        # search in all categories
                        category_condition = self.Android_df["Category"] != " "
                        return category_condition      
                else:
                    self.delay_display("Sorry,I can't understand")
        else:
            category_condition = self.Android_df["Category"] != " "
            
    def Android_get_size_filter(self,run = True):
        self.Android_df["Size"] = pd.to_numeric(self.Android_df["Size"], errors='coerce')
        if run:
            Android_size_max = self.Android_df["Size"].max()
            Android_size_min = self.Android_df["Size"].min()
            Android_size_mean = self.Android_df['Size'].mean()
            
            self.delay_display(f"The max size of Android app is {Android_size_max} MB,\nThe minimun size of Android app is {Android_size_min} MB,\nThe average size of Android app is {Android_size_mean:.2f} MB.\n")
            while True:
                self.delay_display("Please tell me the range of the size (input 2 numbers) or input 'skip'.\n")
                size_input = input()
                size_input = self.process_input(size_input)
                if size_input == 'skip' :
                    size_min_condition = self.Android_df["Size"].fillna(0) > 0
                    size_max_condition = self.Android_df["Size"].fillna(0) < 1000000
                    return size_min_condition,size_max_condition
                try:
                    # get a range of size
                    # transfrom the input into float for searching
                    size_min, size_max = map(float, size_input.split())
                    break
                except:
                        self.delay_display('Your input are not 2 numbers.\n')

            if isinstance(size_min, float) and isinstance(size_max, float):
                    size_min_condition = self.Android_df["Size"] >= size_min
                    size_max_condition = self.Android_df["Size"] <= size_max
                    return size_min_condition,size_max_condition
                        
            else:
                self.delay_display("Sorry,I can't understand.\n")
        else:
            # search in all sizes
            size_min_condition = self.Android_df["Size"].fillna(0) > 0
            size_max_condition = self.Android_df["Size"].fillna(0) < 1000000
            return size_min_condition,size_max_condition
            
    def Android_get_installs_filter(self, run = True):
        self.Android_df["Installs"] = pd.to_numeric(self.Android_df["Installs"], errors='coerce')
        if run:
            Android_installs_max = self.Android_df["Installs"].max()
            Android_installs_min = self.Android_df["Installs"].min()
            Android_installs_mean = self.Android_df["Installs"].mean()
            
            self.delay_display(f"The max Installs of Android app is {Android_installs_max},\nThe minimun Installs of Android app is {Android_installs_min} ,\nThe average Installs of Android app is {Android_installs_mean:.2f}\n")
            while True:
                self.delay_display("Please tell me the number of the installs which should be greater than or skip.\n")
                installs_input = input()
                installs_input = self.process_input(installs_input)
                if installs_input == 'skip':
                    # search in all Installs
                    installs_condition = self.Android_df["Installs"].fillna(0) >= 0
                    return installs_condition
                else:
                    try:
                        installs = float(installs_input)
                        break
                    except:
                        self.delay_display('Your input is not a number.\n')

            if isinstance(installs, float):
                    installs_condition = self.Android_df["Installs"]>=installs
                    return installs_condition     
            else:
                self.delay_display("Sorry,I can't understand.\n")
        else:
            installs_condition = self.Android_df["Installs"].fillna(0) >= 0
            return installs_condition

    def search_Android_app_by_filter(self,category_condition,size_min_condition,size_max_condition,installs_condition):
        
        # make sure the conditions are boolean value
        category_condition = category_condition if category_condition is not None else True
        size_min_condition = size_min_condition if size_min_condition is not None else True
        size_max_condition = size_max_condition if size_max_condition is not None else True
        installs_condition = installs_condition if installs_condition is not None else True
        
        # Based on the filters, the chatbot recommed the highest rating app
        Android_sort_rating_df = self.Android_df.sort_values(by="Rating",ascending=False)
        top_app_df = Android_sort_rating_df.loc[category_condition & size_min_condition & size_max_condition & installs_condition].head(3)
        
        if not top_app_df.empty:

            top_app_name = top_app_df['App'].iloc[0]
            recommend_text = f'The app recommended for you is {top_app_name}.\n'
            self.delay_display(recommend_text)
        else:
            self.delay_display("No apps found matching the filter criteria.\n")


    # analyze the android app's review   
    def Android_app_review_sentiment(self,app_name,guidline_use = False):
        
        if guidline_use:
            intro_text = "As an app developer, user reviews are a crucial source of feedback.\nThey help us understand users' needs, pain points, and their expectations for the app.\n"
            self.delay_display(intro_text)
        else:
            text = f"I can offer you information about the {app_name}'s reviews.\n"
            self.delay_display(text)

        condition = self.Android_review_df['App'] == app_name
        target_df = self.Android_review_df[condition]
        review_count = target_df.shape[0]

        # Dealing with missing value
        target_df_copy = target_df.copy()
        target_df_copy['compound'] = target_df['Translated_Review'].fillna('').apply(self.analyze_sentiment)
        
        # Get all the reviews in the type of "string"
        all_reviews_str = ' '.join(target_df['Translated_Review'].fillna('').apply(str).tolist())
        
        # extract the keywords of all reviews
        Total_keywords = self.extract_keywords(all_reviews_str)
        
        # caculate the average compund of the reviews
        avg_compund = target_df_copy['compound'].mean()
        
        if review_count == 0:
            text = "Sorry,there is no reviews for this app.\n"
            self.delay_display(text)
        else:
            text = f"This {app_name} has {review_count} reviews, and the average compund of it is {avg_compund}.\nThe keywords from all reviews are {Total_keywords}.\n"
            self.delay_display(text)
            

            # Show the three most positive reviews and the three most negative reviews
            target_sort_review_df = target_df_copy.sort_values(by="compound",ascending=False)
            top3_positive_review = target_sort_review_df['Translated_Review'].head(3).tolist()
            top3_negative_review = target_sort_review_df['Translated_Review'].tail(3).tolist()
            
            # extract keywords separately for positive and negative keywords
            positive_keyword_list = []
            negative_keyword_list = []
            for i,j in zip(top3_positive_review,top3_negative_review):
                positive_keyword = self.extract_keywords(i)
                negative_keyword = self.extract_keywords(j)
                
                positive_keyword_list.append(positive_keyword)
                negative_keyword_list.append(negative_keyword)
            
            text1 = f'The positive keywords are {str(positive_keyword_list)}.\nThe negative keywords are{str(negative_keyword_list)}.\n'
            self.delay_display(text1)

            self.delay_display(f"The top 3 positive review is :\nTop 1 - {top3_positive_review[0]},\nTop 2 - {top3_positive_review[1]},\nTop 3 - {top3_positive_review[2]}\n")
            self.delay_display(f"The top 3 negative review is :\nTop 1 - {top3_negative_review[-1]},\nTop 2 - {top3_negative_review[-2]},\nTop 3 - {top3_negative_review[0]}\n")
    
    # random recommend high rating android and ios app
    def Daily_App_Recommendations(self):

        # 1. select app which rating above 3.5
        filtered_apps_android = self.Android_df[self.Android_df['Rating'] > 3.5]
        filtered_apps_apple = self.Apple_df[self.Apple_df['user_rating'] > 3.5]

        # 2. random select 3 apps from them
        random_apps_android = filtered_apps_android.sample(n=3)
        random_apps_apple = filtered_apps_apple.sample(n=3)  

        app_names_android = random_apps_android['App'].tolist()
        app_names_apple = random_apps_apple['track_name'].tolist()


        output_str_android = ', '.join(app_names_android)
        output_str_apple = ', '.join(app_names_apple)

        text = f"Today' recommended apps are:\nAndroid apps: {output_str_android}.\nIos apps: {output_str_apple}.\n"
        self.delay_display(text)
    # Check and simplify input string
    # And also record the user input to chat_log
    def process_input(self, user_input):
        # Check input is string
        if not isinstance(user_input, str):
            raise ValueError('I can only understand text!')
        
        # Check input is less than 500 characters
        if len(user_input) > 500:
            raise ValueError('Too much information! Please only tell me one thing at a time!')

        # Remove non-ascii characters from string
        processed_input = re.sub(r'[^\x00-\x7f]',r'', user_input) 
        processed_input = processed_input.lower()
        
        # record user's original input
        self.chat_log.append(f"User:{user_input}")
        
        return processed_input

    # Function that generates a response based on the processed input
    def generate_response(self, processed_input):
         
        # Classify user intents
        output_probs = self.model.predict_proba(processed_input)
        output_probs = output_probs.tolist()
        max_conf = max(output_probs)
        
        # # Use regex to find a match
        hello_regex = r'\b(hello|hi|hey)\b'
        bye_regex = r'\b(bye|goodbye|end|exit|quit)\b'
        app_desc_regex = r'(give|recommend) me an app about (.+)'
        find_user_group_regex = r'(find|describe) your target user group: (.+)' 
        filter_regex = r'(filter|filters)'
        sentiment_regex = r'\b(attitude|review|view|comment)\b'
        overview_regex = r'\b(overview|summary|total)\b'
        desc_match = re.match(app_desc_regex, processed_input)
        find_user_match = re.match(find_user_group_regex, processed_input)
        
        # If user want to search android app data 
        if re.search(r'\b'+ 'android' + r'\b', processed_input):
            processed_input = processed_input.replace('android','')
            # If there is no matched response type
            if max_conf < 0.3:
                return self.delay_display(random.choice(self.default_responses))
            else:
                max_class = output_probs.index(max_conf)
                # Use a match/case statement which is a neater version of an if-else-if-else statement
                match max_class:
                    case 0:
                        app_name = self.search_Android_app(processed_input)
                        if app_name != False:
                            app_dict = self.search_Android_app_information(app_name)
                            app_category = app_dict["category"]
                            app_installs = app_dict["installs"]
                            app_price = app_dict["price"]
                            app_rating = app_dict["rating"]
                            app_size = app_dict["size"]
                            ask_text = "Would you like to know how the app performs compared to similar products?\n"
                            self.delay_display(ask_text)
                            loop = True
                            while loop:
                                user_input = input()
                                processed_input = self.process_input(user_input)
                                if processed_input == 'yes':
                                    self.Android_category_information(app_category,guidence_use=False)
                                    time.sleep(2)
                                    print("\n\n") 
                                    self.Android_size_information(app_category,app_size,guidence_use=False)
                                    time.sleep(2)
                                    print("\n\n") 
                                    self.Android_price_information(app_category,app_price,guidence_use=False)
                                    time.sleep(2)
                                    print("\n\n") 
                                    self.Android_installs_information(app_category,app_installs,guidence_use=False)
                                    time.sleep(2)
                                    print("\n\n")                                     
                                    self.Android_rating_information(app_category,app_rating,guidence_use=False)
                                    time.sleep(2)
                                    print("\n\n")                                     
                                    loop = False
                                elif processed_input == 'no':
                                    loop = False
                                else:
                                    text = "I'am sorry, I can not understand,please tell me yes or no.\n"
                                    self.delay_display(text)
                            return self.user_reminder("Search Android app by name")
                        
                    case 1:
                        self.overview_Android_market()
                        return self.user_reminder("Overview Andorid market")
                    
                    case 2:
                        self.delay_display("First, I need to find the target app'name.\n")
                        app_name = self.search_Android_app(processed_input)
                        if app_name != False:
                            self.Android_app_review_sentiment(app_name)
                            return self.user_reminder("Check Android app reviews")
                    
                    case 5:
                        # if user want to search app by filter
                        filter_match = re.search(filter_regex,processed_input)
                        if filter_match:
                            category_condition = self.Android_get_category_filter()
                            size_min_condition,size_max_condition = self.Android_get_size_filter()
                            installs_condition = self.Android_get_installs_filter()
                            self.search_Android_app_by_filter(category_condition,size_min_condition,size_max_condition,installs_condition)
                            return self.user_reminder("Search Android app by filters")
                        
                        else:
                            # if the user only want to search app by 1 or 2 filters
                            category_regex = r'\b(category|kind|categories)\b'
                            size_regex = r'\b(size|mb|kb)\b'
                            installs_regex = r'\b(downloads|install|installs)\b'

                            category_match = re.search(category_regex,processed_input)
                            size_match = re.search(size_regex,processed_input)
                            installs_match = re.search(installs_regex,processed_input)

                            if category_match:
                                category_condition = self.Android_get_category_filter()
                            else:
                                category_condition = self.Android_get_category_filter(run=False)

                            if size_match:
                                size_min_condition,size_max_condition = self.Android_get_size_filter()
                            else:
                                size_min_condition,size_max_condition = self.Android_get_size_filter(run=False)

                            if installs_match:
                                installs_condition = self.Android_get_installs_filter()
                            else:
                                installs_condition = self.Android_get_installs_filter(run=False)
                            
                            self.search_Android_app_by_filter(category_condition,size_min_condition,size_max_condition,installs_condition)
                            return self.user_reminder("Search Android app by filters")

                    case 6:
                        self.target_user_Android(guidence_use=False)
                        return self.user_reminder("Target user group of app")
                    
                    # case 7:
                    #     query_str,app_name,app_category_desc = self.find_nearest_categories()
                    #     text = f"For a app about '{query_str}', I can recommend '{app_name}'.\ Here is a sample of the description:\n'{app_category_desc}'.\nI hope that helps! Try putting in a different prompt to get a recommendation for another app.\n"
                    #     self.delay_display(text)
                    #     return self.user_reminder("Search app by description")
       
        elif re.search(r'\b'+ 'ios' + r'\b', processed_input):
            processed_input = processed_input.replace('ios','')
            if max_conf < 0.3:
                return self.delay_display(random.choice(self.default_responses))
            else:
                max_class = output_probs.index(max_conf)
                    # Use a match/case statement which is a neater version of an if-else-if-else statement
                match max_class:
                    case 0:
                        app_name = self.search_Apple_app(processed_input)
                        if app_name != False:
                            app_dict = self.search_Apple_app_information(app_name)
                            return self.user_reminder("Search Ios app")
                    case 1:
                        self.overview_Apple_market()
                        return self.user_reminder("Overview Ios app market")
                    case 7:
                        query_str,app_name,app_desc = self.find_nearest_desc()
                        text = f"For a app about '{query_str}', I can recommend '{app_name}'.\ Here is a sample of the description:\n'{app_desc}'.\nI hope that helps! Try putting in a different prompt to get a recommendation for another app.\n"
                        self.delay_display(text)
                        return self.user_reminder("Search app by description")

        else:
            # Then check for a hello message
            if re.search(hello_regex, processed_input):
                responses = ['Hello',
                         'Nice to meet you',
                         'We have already introduced ourselves...']
                return random.choice(responses)
        
            # Then check for a farewell message
            elif re.search(bye_regex, processed_input):
                self.farewell()
            
            # offer user instruction of this chatbot
            elif re.search(r'\b'+ 'instruction' + r'\b',processed_input):
                instruction_text_Android = "For Android app:\n1. Search the app by name( e.g. I want to search an android app called [Appname] )\n2. Search the app by filter ( e.g. I want to search an android app by size and install )\n3. Search and analyze the app' user reviews( e.g. check android app user review )\n4. Overview the Android Market( e.g. I want to overview the android app market )\n5. Classifieds app based on the user targrt.( e.g. android user group )\n"
                instruction_text_ios = "For Ios app:\n1. Search the app by name( e.g. I want to search an ios app called [Appname] )\n2. recommend app by app description ( e.g. I want to search an ios app by description  )\n3. Overview the IOS Market( e.g. I want to overview the ios app market )\n"
                self.delay_display(instruction_text_Android)
                self.delay_display(instruction_text_ios)
            else:  
                # remind user to contain which type of app data they want to check 
                hint_text = "Please contain the 'Android' or 'Ios' to help us find the proper result for you.\n"
                self.delay_display(hint_text)

        
        # At the beginning, I use the regex to find a match

        # self.Search_Android_app_by_filter()
        # app_name = self.search_Android_app(processed_input)
        # self.search_Android_app_information(app_name)
   
        # check whether the user want to know An overview of the app market
        # if re.search(overview_regex, processed_input):
        #     self.overview_app_market(processed_input)
                    
        # elif re.search(sentiment_regex,processed_input):
        #     self.search_Android_review(processed_input)
               
        # elif desc_match:
        #     query_str = desc_match.group(2)
        #     app_name,app_desc = self.find_nearest_desc(query_str)
        #     des_keyword = self.extract_keywords(app_desc)
        #     return f"For a app about '{query_str}' I can recommend '{app_name}'.\n\n The keywords of the description is {des_keyword}. \n \n   Here is a sample of the description: \n \n ''{app_desc[:250]}'' \n \n I hope that helps! Try putting in a different prompt to get a recommendation for another app."
        
        # elif find_user_match:
        #     query_str = find_user_match.group(2)
        #     app_name,app_categories = self.find_nearest_categories(query_str)
            
        #     return f"For a app about '{query_str}' I can recommend '{app_name}'.\n\n \n \n   Here is a sample of the description: \n \n ''{app_categories}'' \n \n I hope that helps! Try putting in a different prompt to get a recommendation for another app."

        # # If no matches in regex_and_response check for a greeting message
        # elif re.search(hello_regex, processed_input):
        #     responses = ['Hello',
        #                  'Nice to meet you',
        #                  'We have already introduced ourselves...']
        #     return random.choice(responses)
        
        # # Then check for a farewell message
        # elif re.search(bye_regex, processed_input):
        #     self.farewell()

        # # If no matches have been made then give a default response
        # else:
        #     return random.choice(self.default_responses)
            
    # Main response function, print out input message, receive a new input, process it and return a new response
    def respond(self, out_message = None):
        if isinstance(out_message, str): 
            self.delay_display(out_message)

        received_input = self.receive_input()
        try:
            processed_input = self.process_input(received_input)
            response = self.generate_response(processed_input)
            return response
        except ValueError as e:
            return ValueError.message
        
    def save_chatlog_history(self):
        
        # Save chatlog to txt.file
        os.makedirs('Chat_log_history/', exist_ok=True)

        with open(f"Chat_log_history/chat_log_{self.current_time}.txt", 'w',encoding="utf-8") as file:
            for entry in self.chat_log:
                file.write(entry + "\n")
        
        text = f"Chat log saved to 'Chat_log_history/chat_log_{self.current_time}.txt'.\n"
        self.delay_display(text)       
        







