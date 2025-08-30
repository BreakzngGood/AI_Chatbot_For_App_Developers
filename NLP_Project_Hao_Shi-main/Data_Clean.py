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

stemmer = SnowballStemmer('english')
Apple_des_df = pd.read_csv(r'Datasets\appleStore_description.csv')
Android_df = pd.read_csv(r'Datasets\googleplaystore.csv')
Apple_df = pd.read_csv(r'Datasets\AppleStore.csv')

user_group_description_dict_Android = {

        "ART_AND_DESIGN": r"Overall, the users of Art and Design apps are a creative and visually-oriented group, primarily composed of younger individuals who have a strong desire for expression and artistic creation. They use these apps to customize and create unique works of art, which they often share on social media to showcase their individuality. In terms of user experience, they tend to seek easy-to-use yet creatively rich design tools that allow them to freely express themselves in their artistic endeavors.",
        "AUTO_AND_VEHICLES": r"The AUTO AND VEHICLES category targets a wide range of users, but they all share a common interest in improving their driving experience, ensuring the health and safety of their vehicles, and making informed decisions about car purchases. These users are practical, safety-conscious, and often tech-savvy, looking for tools that integrate seamlessly into their daily lives, whether its through enhanced driving convenience or car maintenance management.",
        "BEAUTY": r"The Beauty app category attracts a diverse group of users, primarily women, who are highly interested in enhancing their appearance, maintaining healthy skin, exploring fashion trends, and improving their overall wellness. These users are tech-savvy, social media-conscious, and motivated by care, personal expression, and staying up-to-date with beauty and fashion trends. They seek convenient tools to enhance their beauty routines, improve their es, and discover new fashion ideas, with an increasing focus on natural and holistic beauty solutions.",
        "BOOKS_AND_REFERENCE": r"The BOOKS AND REFERENCE category serves a wide range of users, from avid readers of all genres to students, professionals, and religious readers. These users are tech-savvy and prefer digital reading solutions for their convenience, portability, and customization. They are interested in accessing both free and premium content across various formats (eBooks, audiobooks, reference tools) and prioritize platforms that allow for easy discovery of new material. Whether they are reading for personal enjoyment, academic purposes, or spiritual growth, these users seek platforms that offer a variety of content types and support a seamless reading experience across devices.",
        'BUSINESS': r"The BUSINESS app category primarily caters to entrepreneurs, business owners, and professionals looking to network, collaborate, and grow their businesses. Users in this category are motivated by professional development, business growth, and global connectivity. They actively participate in events, seek mentorship, and use live-streaming tools to engage with their audience and promote their brands. These users value networking opportunities and need apps that help them access resources, connect with peers, and stay informed about the latest industry trends and events.",
        'COMICS': r"The COMICS app category caters to a wide range of comic book enthusiasts, from superhero fans to webcomic and graphic novel readers. The primary users are passionate about exploring various genres, whether it's superhero comics, indie webcomics, or graphic novels. They are likely tech-savvy, enjoy interactive platforms, and value easy access to a large catalog of content. Subscription services like Marvel Unlimited and DC Comics are popular with those seeking a vast library of comics, while platforms like LINE Webtoon and Tapas attract users looking for creative and diverse webcomics. These users are highly engaged with their comic apps, often participating in communities, leaving feedback, and sharing their favorite stories..",
        'COMMUNICATION': r"The COMMUNICATION app category serves a diverse range of users, from gamers and community builders to corporate employees and casual internet users. Users in this category are looking for apps that facilitate real-time communication, whether for gaming, work collaboration, chat with friends or personal messaging. They value seamless, secure, and efficient communication, and their needs range from socializing with peers in gaming communities to managing tasks and work-related communications. While the category includes specialized tools for different purposes, users generally seek apps that simplify their communication experience and offer features like privacy, speed, and integration across platforms..",
        'DATING': r"The DATING app category here caters to young adults, primarily those looking for fun, love,lover,a relationship,flirtatious, and sometimes adult-themed interactions. These users value seamless communication, playful emojis, and interactive experiences such as live streaming and casual games. The primary demographic is tech-savvy, looking for apps that allow them to engage in lighthearted, intimate conversations and social interactions without interruptions or privacy concerns. They enjoy playful communication, adult content, and real-time engagement through games or live streaming. The apps in this category target users seeking entertainment, casual dating, and social fun in a more informal and engaging digital environment.",
        "EDUCATION": r"The EDUCATION app category is aimed at motivated learners who are looking to acquire new knowledge and skills across a variety of fields, including programming, language learning, online academic courses, and inspiration from thought leaders. These users are typically tech-savvy, enjoy interactive learning experiences, and seek flexible, on-demand access to educational resources. The target audience is broad, ranging from students",
        'ENTERTAINMENT': r"The ENTERTAINMENT app category is tailored to users who are passionate about consuming a wide variety of video content, including movies, TV shows, live events, and exclusive programming. These users enjoy the flexibility of on-demand streaming and value premium, exclusive content from services like Netflix, HBO, Showtime, and Telemundo. The target audience spans across different age groups, with a particular focus on adults who are willing to invest in subscriptions to access high-quality entertainment. The apps in this category cater to users seeking",
        'EVENTS': r"The EVENTS app category targets users who are interested in discovering, attending, and engaging with live events in various forms—whether that's concerts, fitness challenges, cultural festivals, or social gatherings. The ideal user is someone who enjoys exploring local or regional experiences, often on short notice, and values seamless access to ticket purchasing and event details. Users may also be motivated by their interests in fitness, socializing, or cultural events, and they seek platforms that provide personalized event recommendations, ticketing convenience, and social engagement opportunities.",
        'FINANCE': r"In conclusion, the FINANCE app category caters to a broad spectrum of users, from those seeking basic banking solutions to those interested in luxury or status-enhancing financial tools. The common thread across these users is a preference for secure, user-friendly apps that integrate seamlessly into their daily lives..",
        'FOOD_AND_DRINK': r"In conclusion, the FOOD AND DRINK app category serves individuals who are passionate about food, whether through cooking, dining out, or discovering new meal ideas. Users value convenience, variety, and the ability to save on food-related purchases.",
        'HOUSE_AND_HOME': r"The target users of apps in the HOUSE AND HOME category are individuals interested in improving and personalizing their living spaces, whether through home decoration, gardening, DIY projects, or home buying and selling. These users are likely focused on home aesthetics, budget-friendly solutions, and practical home improvement ideas.",
        'LIBRARIES_AND_DEMO': r"In conclusion, the LIBRARIES AND DEMO app category serves a diverse group of users, including those seeking knowledge through religious, philosophical, or academic texts, as well as software developers needing technical tools for project management. Additionally, users of reading apps value customization options for a personalized reading experience.",
        'LIFESTYLE': r"In conclusion, the LIFESTYLE app category caters to users who are interested in enriching their everyday lives through travel, creativity, socializing, and entertainment. They are individuals who value personalization, leisure activities, and connecting with others in meaningful ways.",
        'FAMILY': r"Based on the apps listed under the FAMILY category, the target user group is quite varied, consisting of individuals and households with a broad range of entertainment interests and family friendly. These users likely value activities that are both fun and engaging,enjoy time with family members, with a mix of interactive media, gaming, music, and pop culture.",
        'GAME': r"Based on the apps listed under the GAME category, the target users are likely to be individuals who are passionate about gaming, particularly those who enjoy action-packed, competitive, and immersive gaming experiences. These users are primarily engaged in first-person shooters (FPS), strategy games, and multiplayer online games. The profile is likely to attract younger audiences, especially teens and young adults, who are active gamers with a strong interest in gaming communities and competitive play.",
        'MEDICAL': r"Based on the apps listed under the MEDICAL category, the target users are likely individuals who are focused on managing their health, seeking information on medical conditions, or dealing with specific health-related concerns. The apps suggest a user base that may consist of people actively involved in care, chronic condition management, and those seeking support, education, or monitoring tools related to health.",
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


def safe_convert_to_float(x):
    try:
        return float(x) if x else float('nan')  # Ensure empty strings become NaN
    except :
        return float('nan')  # Return NaN for invalid values


def stem_words(text):
    
# 2. Remove non-letters 
    letters_only = re.sub("[^\w\s]", " ", text) 

# 3. Convert to lowercase and tokenize into words
    words = word_tokenize(letters_only.lower())  

# 4. Remove stop words
    stops = set(stopwords.words("english"))
    meaningful_words = [w for w in words if not w in stops]

# 5. Stem words 
    stemmed_words = [stemmer.stem(w) for w in meaningful_words]

# 6. Join the words back into one string separated by space, and return the result
    return " ".join(stemmed_words)

def Android_data_clean():
    # - Installs : Remove + and ,

    Android_df['Installs'] = Android_df['Installs'].apply(lambda x: x.replace('+', '') if '+' in str(x) else x)
    Android_df['Installs'] = Android_df['Installs'].apply(lambda x: x.replace(',', '') if ',' in str(x) else x)
    # Android_df['Installs'] = Android_df['Installs'].replace({',': '', '+': ''}, regex=True)

    # 尝试将 Installs 转换为数字，无法转换的将变为 NaN
    Android_df['Installs'] = pd.to_numeric(Android_df['Installs'], errors='coerce')
    # Android_df['Installs'] = Android_df['Installs'].apply(lambda x: int(x))

    # - Size : Remove 'M', Replace 'k' and divide by 10^-3
    
    Android_df['Size'] = Android_df['Size'].apply(lambda x: str(x).replace('Varies with device', 'NaN') if 'Varies with device' in str(x) else x)

    Android_df['Size'] = Android_df['Size'].apply(lambda x: str(x).replace('M', '') if 'M' in str(x) else x)
    Android_df['Size'] = Android_df['Size'].apply(lambda x: str(x).replace(',', '') if ',' in str(x) else x)
    Android_df['Size'] = Android_df['Size'].apply(lambda x: str(x).replace('+', '') if '+' in str(x) else x)
    Android_df['Size'] = Android_df['Size'].apply(lambda x: float(str(x).replace('k', '')) / 1000 if 'k' in str(x) else x)


    Android_df['Size'] = Android_df['Size'].dropna().apply(lambda x: float(x))
    Android_df['Installs'] = Android_df['Installs'].apply(lambda x: float(x))
    
    # - Price: Remove '$', Convert it to float
    Android_df['Price'] = Android_df['Price'].apply(lambda x: str(x).replace('$', '') if '$' in str(x) else str(x))
    Android_df['Price'] = Android_df['Price'].apply(safe_convert_to_float)
    
    Android_df['Rating'] = Android_df['Rating'].apply(safe_convert_to_float)
    # Android_df['Reviews'] = Android_df['Reviews'].apply(lambda x: int(x))
# Convert the cleaned values to float, while handling possible errors
def Apple_data_clean():

    Apple_df['size_bytes'] = Apple_df['size_bytes'].dropna()
    Apple_df['size_bytes'] = Apple_df['size_bytes'].apply(lambda x: round(x / (1024 * 1024), 2))

Android_data_clean()
Apple_data_clean()

# use stem to process the app description 
# handle 'NaN' number
Apple_des_df['cleaned_app_desc'] = Apple_des_df["app_desc"].apply(stem_words).fillna('')

# Add the user description according to the app type
Android_df['user_description'] = Android_df['Category'].map(user_group_description_dict_Android)
Android_df['user_description'] = Android_df['user_description'].fillna('')

Android_df['cleaned_user_description'] = Android_df['user_description'].apply(stem_words)
Android_df['cleaned_user_description'] = Android_df['cleaned_user_description'].fillna('')

Apple_des_df.to_csv("New appleStore_description.csv", index=False)
Android_df.to_csv("New googleplaystore.csv", index=False)
Apple_df.to_csv("New AppleStore.csv", index=False)